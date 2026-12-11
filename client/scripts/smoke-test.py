"""Smoke test of the real Electron app against a local Conductor (mock brain + face).

Launches Electron with Chromium's fake camera/mic and a throwaway config dir, drives the
UI over the DevTools protocol, and reports what the player and avatar view measured.

    # terminal 1 (server/):  python -m conductor.dev
    # terminal 2 (client/):  python scripts/smoke-test.py      (needs: pip install websockets)
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

CLIENT = Path(__file__).resolve().parent.parent
PORT = 9333


async def main() -> int:
    cfg_dir = tempfile.mkdtemp(prefix="lp-smoke-")
    Path(cfg_dir, "config.json").write_text(json.dumps({"podUrl": "localhost:8800", "token": "dev", "cameraFps": 2, "captions": True}))
    electron = CLIENT / "node_modules" / "electron" / "dist" / ("electron.exe" if os.name == "nt" else "electron")
    proc = subprocess.Popen(
        [str(electron), ".", f"--remote-debugging-port={PORT}", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
        cwd=CLIENT, env={**os.environ, "LIVEPERSONA_CONFIG_DIR": cfg_dir},
    )
    try:
        target = None
        for _ in range(60):
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                target = next((p for p in pages if p.get("url", "").startswith("app://")), None)
                if target:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        if not target:
            print("FAIL: Electron window did not come up")
            return 1
        async with websockets.connect(target["webSocketDebuggerUrl"], max_size=None) as ws:
            n = 0

            async def ev(expr: str):
                nonlocal n
                n += 1
                await ws.send(json.dumps({"id": n, "method": "Runtime.evaluate", "params": {"expression": expr, "returnByValue": True}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == n:
                        return msg["result"].get("result", {}).get("value")

            await asyncio.sleep(1.5)
            await ev("document.getElementById('connect').click()")
            await asyncio.sleep(8)
            first = await ev("JSON.stringify(lpDebug())")
            await asyncio.sleep(5)
            second = await ev("JSON.stringify(lpDebug())")
            state = await ev("document.getElementById('state').textContent")
            caption = await ev("document.getElementById('captions').textContent")
            title = await ev("document.title")
            n += 1
            await ws.send(json.dumps({"id": n, "method": "Page.captureScreenshot", "params": {"format": "png"}}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("id") == n:
                    shot = Path(tempfile.gettempdir()) / "livepersona-smoke.png"
                    shot.write_bytes(__import__("base64").b64decode(msg["result"]["data"]))
                    print("screenshot:", shot)
                    break
            await ev("document.getElementById('connect').click()")
            await asyncio.sleep(1)
            after = await ev("document.getElementById('state').textContent")
        a, b = json.loads(first), json.loads(second)
        if "player" not in b or not b["player"]:
            print("FAIL: call not live:", state, b)
            return 1
        print("state:", state, "| title:", title, "| after hang-up:", after)
        print("caption:", caption)
        print("t=8s :", json.dumps(a))
        print("t=13s:", json.dumps(b))
        decoded = b["framesDecoded"] - a["framesDecoded"]
        dropped = b["framesDropped"] - a["framesDropped"]
        played = b["player"]["startT"] - a["player"]["startT"]
        print(f"over 5 s: frames decoded {decoded}, dropped {dropped}, shown/s now {b['fps']}, audio advanced {played:.0f} ms, underruns {b['player']['underruns']}")
        ok = state == "Live" and b["fps"] >= 20 and abs(played - 5000) < 600 and dropped <= decoded * 0.1
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        proc.terminate()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
