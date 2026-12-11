"""A fake MiniCPM-o worker speaking the real /v1/worker/duplex protocol (for tests and offline dev).

Behaviour: after session.init → session.created. For each input.append unit it
answers ``listen`` unless the unit was loud, in which case the *next* unit gets
a spoken reply (text + 1 s of 24 kHz audio), then ``listen``.

Run standalone:  python tests/fake_minicpm.py --port 22400
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json

import numpy as np
import websockets


class FakeWorker:
    def __init__(self) -> None:
        self.inits: list[dict] = []
        self.units: list[dict] = []
        self.sessions = 0
        self.close_after_units: int | None = None  # simulate a session cap
        self.step_s = 0.05  # compute time per unit (> 1.0 simulates a brain slower than real time)
        self.kv_per_unit = 100  # conversation-memory growth reported per unit (tokens)
        self.server = None

    async def handler(self, ws) -> None:
        self.sessions += 1
        first = json.loads(await ws.recv())
        assert first["type"] == "session.init", first
        self.inits.append(first["payload"])
        await ws.send(json.dumps({"type": "session.created", "session_id": f"sess_{self.sessions}", "mode": "full_duplex"}))
        reply_next = False
        n = 0
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg["type"] == "session.close":
                    await ws.send(json.dumps({"type": "session.closed", "reason": msg.get("reason")}))
                    return
                assert msg["type"] == "input.append"
                self.units.append(msg["input"])
                n += 1
                iid = msg["input"].get("input_id")
                metrics = {"wall_clock_ms": round(self.step_s * 1000 + n * 0.01, 2), "kv_cache_length": n * self.kv_per_unit}
                audio = np.frombuffer(base64.b64decode(msg["input"]["audio"]), dtype="<f4")
                loud = float(np.sqrt(np.mean(audio**2))) > 0.02
                await asyncio.sleep(self.step_s)  # inference time
                if reply_next:
                    reply_next = False
                    t = np.arange(24000) / 24000
                    speech = (0.2 * np.sin(2 * np.pi * 200 * t)).astype("<f4")
                    await ws.send(json.dumps({"type": "response.output.delta", "kind": "text", "text": "Hello there.", "input_id": iid, "metrics": metrics}))
                    await ws.send(json.dumps({"type": "response.output.delta", "kind": "audio", "input_id": iid, "metrics": metrics,
                                              "audio": base64.b64encode(speech.tobytes()).decode()}))
                else:
                    await ws.send(json.dumps({"type": "response.output.delta", "kind": "listen", "input_id": iid, "metrics": metrics}))
                    if loud:
                        reply_next = True
                if self.close_after_units and n >= self.close_after_units:
                    await ws.send(json.dumps({"type": "session.closed", "reason": "timeout"}))
                    return
        except websockets.ConnectionClosed:
            pass

    async def start(self, port: int = 0) -> int:
        self.server = await websockets.serve(self.handler, "127.0.0.1", port, max_size=64 * 1024 * 1024)
        return self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server:
            self.server.close()
            await self.server.wait_closed()


async def _main(port: int) -> None:
    worker = FakeWorker()
    await worker.start(port)
    print(f"fake MiniCPM-o worker on ws://127.0.0.1:{port}/v1/worker/duplex")
    await asyncio.Future()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=22400)
    asyncio.run(_main(ap.parse_args().port))
