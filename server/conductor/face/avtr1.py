"""AVTR-1 face engine (runs inside the avtr-1 pixi environment on the pod).

Verified against avaturn-live/avtr-1 (scripts/generate_offline.py, src/avtr1_renderer):
  * ``Pipeline.from_artifacts(avatar_ids=[...], portraits_dir=..., out_size=(H, W))``
  * ``Chunk(audio_speech, audio_listen)``: both 16 kHz float32, length
    ``(chunk_size + future_size) * frame_len + audio_shift`` = (5+5)*640+80 = 6480,
    i.e. the current 200 ms plus 205 ms of look-ahead.
  * ``pipeline.process_chunk(avatar, chunk, state, RenderOptions(...))`` -> (state, frames);
    ``state=None`` starts a new session; frames are I420 ``Frame.data`` arrays.
"""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .base import FaceEngine, RawFrame
from .portrait import prepare_portrait

log = logging.getLogger(__name__)


class Avtr1Face(FaceEngine):
    name = "avtr1"

    def __init__(self, *, avatar: str, background: str | None, out_size: tuple[int, int], flatten: bool = True) -> None:
        self.avatar_spec = avatar
        self.flatten = flatten
        self.background = background
        self.out_size = out_size
        self.height, self.width = out_size
        self._pipeline: Any = None
        self._avatar: Any = None
        self._options: Any = None
        self._options_cls: Any = None
        self._bg_id: str = "transparent"
        self.motion: dict = {}
        self._chunk_cls: Any = None

    def load(self) -> None:
        from avtr1_renderer.pipeline import Pipeline  # type: ignore
        from avtr1_renderer.types import Chunk, RenderOptions  # type: ignore

        self._chunk_cls = Chunk
        self._options_cls = RenderOptions
        portraits_dir = None
        avatar_id = self.avatar_spec
        if avatar_id.lower().endswith(".png") or "/" in avatar_id:
            path = Path(avatar_id)
            if not path.is_file():
                raise FileNotFoundError(f"persona avatar portrait not found: {path}")
            if self.flatten:
                path = self._flatten_portrait(path)
            portraits_dir, avatar_id = path.parent, path.stem

        t0 = time.monotonic()
        log.info("loading AVTR-1 pipeline (avatar=%s, out_size=%s)…", avatar_id, self.out_size)
        pipeline, registry = Pipeline.from_artifacts(
            avatar_ids=[avatar_id], portraits_dir=portraits_dir, out_size=self.out_size
        )
        self._pipeline = pipeline
        self._avatar = registry[avatar_id]
        self.height, self.width = (int(x) for x in self._avatar.source.shape[-2:])

        mg = pipeline._motion_generator  # noqa: SLF001 - same access as upstream generate_offline.py
        self.frames_per_step = int(mg.chunk_size)
        self.step_samples = int(mg.chunk_size * mg.frame_len)
        self.window_samples = int((mg.chunk_size + mg.future_size) * mg.frame_len + mg.audio_shift)

        backgrounds = sorted(k for k in pipeline._backgrounds if k != "transparent")  # noqa: SLF001
        bg = self._choose_background(backgrounds, warn=True)
        log.info("AVTR-1 background: %s (available: %s)", bg, ", ".join(backgrounds))
        self._bg_id = bg
        self._options = self._build_options()
        log.info(
            "AVTR-1 loaded in %.1fs: %dx%d, %d frames/step, window %d samples",
            time.monotonic() - t0, self.width, self.height, self.frames_per_step, self.window_samples,
        )

        # Warm up TensorRT (first calls allocate / autotune) and report the per-chunk latency.
        silence = np.zeros(self.window_samples, dtype=np.float32)
        state = None
        times = []
        for _ in range(6):
            t = time.perf_counter()
            state, frames = self.render(state, silence, silence)
            for _frame in frames:
                pass
            times.append((time.perf_counter() - t) * 1000)
        log.info("AVTR-1 warm-up per-chunk ms: %s", ", ".join(f"{x:.0f}" for x in times))

    def _choose_background(self, available: list[str], warn: bool = False) -> str:
        bg = self.background
        if bg is not None and (bg in available or bg == "transparent"):
            return bg
        if bg is not None and warn:
            log.warning("background %r not found; available: %s", bg, available)
        return "plain_white" if "plain_white" in available else (available[0] if available else "transparent")

    def _flatten_portrait(self, path: Path) -> Path:
        """Composite a transparent portrait onto the chosen background once (see portrait.py)."""
        from avtr1_renderer.avtr1_artifact_manager import get_artifact_manager  # type: ignore

        bg_dir = Path(get_artifact_manager().get_artifact_path("backgrounds"))
        available = sorted(p.stem for p in bg_dir.glob("*.png"))
        bg = self._choose_background(available)
        bg_path = bg_dir / f"{bg}.png" if bg in available else None
        cache = Path(tempfile.gettempdir()) / "livepersona-portraits"
        out, notes = prepare_portrait(path, self.out_size, bg_path, cache)
        for note in notes:
            log.warning("portrait %s: %s", path.name, note)
        if out != path:
            log.info("using prepared portrait %s", out)
        return out

    def _build_options(self) -> Any:
        # Motion knobs are read per chunk by the motion generator (cfg_* go straight into the TRT
        # decode engine as inputs), so changing them needs no rebuild or restart.
        return self._options_cls(pixel_format="yuv_i420", bg_id=self._bg_id, stream_frames=True, **self.motion)

    def configure(self, motion: dict) -> None:
        self.motion = dict(motion)
        if self._options_cls is not None:  # loaded: takes effect from the next chunk
            self._options = self._build_options()

    def new_state(self) -> Any:
        return None  # process_chunk(state=None) starts a fresh motion state

    def render(self, state: Any, speech: np.ndarray, listen: np.ndarray) -> tuple[Any, Iterator[RawFrame]]:
        chunk = self._chunk_cls(
            audio_speech=np.ascontiguousarray(speech, dtype=np.float32),
            audio_listen=np.ascontiguousarray(listen, dtype=np.float32),
        )
        next_state, frames = self._pipeline.process_chunk(self._avatar, chunk, state, self._options)
        return next_state, (("i420", f.data) for f in frames)
