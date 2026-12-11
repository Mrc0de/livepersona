"""Face engine interface + the driver that runs it off the event loop and JPEG-encodes frames."""

from __future__ import annotations

import asyncio
import os
import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from ..audio import FACE_STEP

log = logging.getLogger(__name__)

# OpenCV sizes its own thread pool from the visible CPU count (the whole host in a container);
# keep it to the per-process budget pod/env.sh computes from the cgroup quota.
cv2.setNumThreads(int(os.environ.get("LP_THREADS") or os.environ.get("OMP_NUM_THREADS") or 4))

# A rendered frame before encoding: ("bgr", HxWx3 uint8) or ("i420", (3H/2)xW uint8).
RawFrame = tuple[str, np.ndarray]


class FaceEngine(ABC):
    """Turns 200 ms of (speech, listen) audio into 5 video frames.

    ``render`` receives the *current* 200 ms plus the look-ahead the engine
    needs (``window_samples`` in total, 16 kHz float32) for both tracks.
    """

    name = "face"
    width = 512
    height = 512
    fps = 25
    frames_per_step = 5
    step_samples = FACE_STEP  # 3200 @16 kHz = 200 ms
    window_samples = FACE_STEP * 2 + 80  # AVTR-1: (5 + 5) * 640 + 80 = 6480

    @abstractmethod
    def load(self) -> None:
        """Blocking one-time load (engines, avatar). Called at startup in a worker thread."""

    @abstractmethod
    def new_state(self) -> Any:
        """Fresh per-session motion state."""

    def configure(self, motion: dict) -> None:
        """Per-call motion settings (validated persona.yaml `face:`); {} means engine defaults."""
        self.motion = dict(motion)

    @abstractmethod
    def render(self, state: Any, speech: np.ndarray, listen: np.ndarray) -> tuple[Any, Iterator[RawFrame]]:
        """Returns (next_state, frame iterator). Iterating does the actual per-frame work."""


def encode_jpeg(frame: RawFrame, quality: int) -> bytes:
    kind, data = frame
    if kind == "i420":
        bgr = cv2.cvtColor(data, cv2.COLOR_YUV2BGR_I420)
    elif kind == "bgr":
        bgr = data
    else:
        raise ValueError(f"unknown frame kind {kind!r}")
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


class FaceDriver:
    """Process-wide owner of the face engine.

    All engine calls happen on one dedicated thread (GPU/TensorRT contexts
    stay on a single thread); JPEG encoding runs in a separate pool so it
    overlaps with rendering the next frame and never blocks the event loop.
    """

    def __init__(self, engine: FaceEngine, jpeg_quality: int = 85) -> None:
        self.engine = engine
        self.jpeg_quality = jpeg_quality
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face")
        self._enc = ThreadPoolExecutor(max_workers=4, thread_name_prefix="jpeg")
        self.loaded = False
        self.load_error: str | None = None

    async def load(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._gpu, self.engine.load)
            self.loaded = True
            log.info("face engine %s ready (%dx%d)", self.engine.name, self.engine.width, self.engine.height)
        except Exception as exc:  # noqa: BLE001
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.exception("face engine failed to load")
            raise

    async def new_state(self) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._gpu, self.engine.new_state)

    async def step(self, state: Any, speech: np.ndarray, listen: np.ndarray) -> tuple[Any, list[bytes]]:
        loop = asyncio.get_running_loop()
        quality = self.jpeg_quality

        def work() -> tuple[Any, list[bytes]]:
            next_state, frames = self.engine.render(state, speech, listen)
            futures = [self._enc.submit(encode_jpeg, frame, quality) for frame in frames]
            return next_state, [f.result() for f in futures]

        return await loop.run_in_executor(self._gpu, work)

    def shutdown(self) -> None:
        self._gpu.shutdown(wait=False, cancel_futures=True)
        self._enc.shutdown(wait=False, cancel_futures=True)


def create_face_engine(
    kind: str, *, avatar: str, background: str | None, height: int, width: int, flatten_portrait: bool = True
) -> FaceEngine:
    if kind == "mock":
        from .mock import MockFace

        return MockFace()
    if kind == "avtr1":
        from .avtr1 import Avtr1Face

        return Avtr1Face(avatar=avatar, background=background, out_size=(height, width), flatten=flatten_portrait)
    raise SystemExit(f"Unknown LIVEPERSONA_FACE={kind!r} (expected 'avtr1' or 'mock')")
