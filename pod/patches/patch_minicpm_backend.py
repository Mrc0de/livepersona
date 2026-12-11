"""Patch MiniCPM-o-Demo's py_backend/server.py so a failed session close can't wedge the backend.

Upstream bug (seen on the pod): BackendProtocolSession.close() runs _drain_finalize(),
duplex_stop() and duplex_cleanup() and only *then* calls state.forget(). If any of those raise
(e.g. after a CUDA OOM or an interrupted finalize), forget() never runs, active_session_id stays
set, and every later session is refused with "backend already has an active session" until the
backend process is restarted. The /sessions/{id}/close endpoint can't help either: the session
is already marked closed, so close() returns immediately.

This makes each cleanup step best-effort (logged) and releases the slot in `finally`.
Idempotent; if upstream changed the code, it warns and leaves the file alone.

    python patch_minicpm_backend.py /workspace/minicpm-o-demo/py_backend/server.py
"""

from __future__ import annotations

import sys
from pathlib import Path

MARKER = "[livepersona patch] always release the backend's active-session slot"

OLD = """        self.closed = True
        await self._drain_finalize()

        if self.mode == "full_duplex":
            with suppress(Exception):
                await asyncio.to_thread(self.backend.duplex_stop)
            await self._drain_finalize()
            await asyncio.to_thread(self.backend.duplex_cleanup)

        if emit_event:
            with suppress(Exception):
                await self.send(
                    "session.closed",
                    session_id=self.session_id,
                    reason=reason,
                    usage=self._usage.snapshot(),
                )
        with suppress(Exception):
            await self.ws.close(code=1000, reason=reason)
        await self.state.forget(self.session_id)
"""

NEW = """        self.closed = True
        try:  # """ + MARKER + """
            for step in ("drain", "stop", "drain", "cleanup"):
                if step != "drain" and self.mode != "full_duplex":
                    continue
                try:
                    if step == "drain":
                        await self._drain_finalize()
                    elif step == "stop":
                        await asyncio.to_thread(self.backend.duplex_stop)
                    else:
                        await asyncio.to_thread(self.backend.duplex_cleanup)
                except Exception:
                    logger.exception("session %s: close step %r failed (continuing)", self.session_id, step)

            if emit_event:
                with suppress(Exception):
                    await self.send(
                        "session.closed",
                        session_id=self.session_id,
                        reason=reason,
                        usage=self._usage.snapshot(),
                    )
            with suppress(Exception):
                await self.ws.close(code=1000, reason=reason)
        finally:
            await self.state.forget(self.session_id)
"""


def main(path: str) -> int:
    p = Path(path)
    if not p.is_file():
        print(f"[patch] {p} not found; skipped")
        return 0
    text = p.read_text(encoding="utf-8")
    if MARKER in text:
        print("[patch] MiniCPM-o backend session-close fix: already applied")
        return 0
    if text.count(OLD) != 1:
        print("[patch] WARNING: MiniCPM-o backend code changed upstream; session-close fix NOT applied "
              "(a crashed session may need pod/start.sh to recover)")
        return 0
    p.write_text(text.replace(OLD, NEW), encoding="utf-8")
    print("[patch] MiniCPM-o backend session-close fix applied")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "py_backend/server.py"))
