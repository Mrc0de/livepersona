"""Procedural cartoon face for local development (no GPU).

It honours the same contract as AVTR-1: the mouth follows the speech track,
the face nods / raises its brows / looks at you while the listening track is
active, and it blinks and sways when nobody talks. That makes the whole
pipeline (timing, lip-sync, barge-in) testable on a laptop.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..audio import rms
from .base import FaceEngine, RawFrame

W = H = 512
SKIN = (150, 185, 230)
HAIR = (40, 45, 70)
LIP = (70, 60, 170)
MOUTH_IN = (40, 30, 90)
IRIS = (120, 90, 40)


@dataclass
class _State:
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())
    t: float = 0.0  # seconds since session start
    mouth: float = 0.0
    listen: float = 0.0
    listen_hold: float = 0.0  # seconds of sustained listening
    brow: float = 0.0
    blink_at: float = 2.0
    blink_t: float = -1.0
    gaze: np.ndarray = field(default_factory=lambda: np.zeros(2))
    gaze_target: np.ndarray = field(default_factory=lambda: np.zeros(2))
    next_saccade: float = 1.0
    nod_t: float = -1.0
    next_nod_ok: float = 0.0


class MockFace(FaceEngine):
    name = "mock"
    width = W
    height = H

    def load(self) -> None:
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        top = np.array([70, 48, 38], np.float32)
        bottom = np.array([30, 22, 18], np.float32)
        self._bg = (top * (1 - y) + bottom * y).repeat(W, axis=1).astype(np.uint8)
        cv2.putText(self._bg, "MOCK FACE", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 120, 110), 1, cv2.LINE_AA)

    def new_state(self) -> _State:
        return _State()

    def render(self, state: _State, speech: np.ndarray, listen: np.ndarray) -> tuple[_State, Iterator[RawFrame]]:
        seg = self.step_samples // self.frames_per_step  # 640 samples = 40 ms
        frames: list[RawFrame] = []
        for i in range(self.frames_per_step):
            s = speech[i * seg:(i + 1) * seg]
            lv = listen[i * seg:(i + 1) * seg]
            frames.append(("bgr", self._frame(state, rms(s), rms(lv), 1.0 / self.fps)))
        return state, iter(frames)

    # --- animation -------------------------------------------------------
    def _frame(self, st: _State, speech_level: float, listen_level: float, dt: float) -> np.ndarray:
        st.t += dt
        target_mouth = min(1.0, speech_level * 6.0)
        st.mouth += (target_mouth - st.mouth) * (0.65 if target_mouth > st.mouth else 0.4)
        listening = listen_level > 0.015 and st.mouth < 0.15
        st.listen += ((1.0 if listening else 0.0) - st.listen) * 0.15
        st.listen_hold = st.listen_hold + dt if listening else max(0.0, st.listen_hold - dt * 2)
        st.brow += ((0.6 * st.listen + 0.5 * st.mouth) - st.brow) * 0.2

        # Blink every 2–5 s.
        if st.t >= st.blink_at:
            st.blink_t = st.t
            st.blink_at = st.t + float(st.rng.uniform(2.0, 5.0))
        blink = 0.0
        if st.blink_t >= 0:
            p = (st.t - st.blink_t) / 0.16
            blink = math.sin(math.pi * p) if 0 <= p <= 1 else 0.0

        # Gaze: look at the viewer while listening/talking, wander when idle.
        if st.t >= st.next_saccade:
            spread = 0.25 if (st.listen > 0.5 or st.mouth > 0.1) else 0.9
            st.gaze_target = st.rng.uniform(-spread, spread, 2)
            st.next_saccade = st.t + float(st.rng.uniform(0.6, 2.5))
        st.gaze += (st.gaze_target - st.gaze) * 0.35

        # Nod after ~1 s of sustained listening, at most every 2.5 s.
        if st.listen_hold > 1.0 and st.t >= st.next_nod_ok:
            st.nod_t = st.t
            st.next_nod_ok = st.t + 2.5
        nod = 0.0
        if st.nod_t >= 0:
            p = (st.t - st.nod_t) / 0.7
            nod = math.sin(2 * math.pi * p) * (1 - p) if 0 <= p <= 1 else 0.0

        sway_x = 6 * math.sin(st.t * 0.5) + 2 * math.sin(st.t * 1.7)
        sway_y = 3 * math.sin(st.t * 0.8) + 14 * nod + 2 * st.mouth * math.sin(st.t * 9)
        return self._draw(st, sway_x, sway_y, blink)

    def _draw(self, st: _State, dx: float, dy: float, blink: float) -> np.ndarray:
        img = self._bg.copy()
        S = 4  # sub-pixel precision for smooth motion
        cx, cy = 256 + dx, 270 + dy

        def P(x: float, y: float) -> tuple[int, int]:
            return int(round((cx + x) * S)), int(round((cy + y) * S))

        def R(a: float, b: float) -> tuple[int, int]:
            return int(round(a * S)), int(round(b * S))

        aa = cv2.LINE_AA
        # Neck + shoulders.
        cv2.ellipse(img, P(0, 250), R(190, 90), 0, 180, 360, (90, 70, 60), -1, aa, 2)
        cv2.rectangle(img, P(-38, 120), P(38, 200), SKIN, -1, aa, 2)
        # Hair (back), head, hair (fringe).
        cv2.ellipse(img, P(0, -30), R(165, 185), 0, 0, 360, HAIR, -1, aa, 2)
        cv2.ellipse(img, P(0, 0), R(140, 175), 0, 0, 360, SKIN, -1, aa, 2)
        cv2.ellipse(img, P(0, -120), R(150, 80), 0, 180, 360, HAIR, -1, aa, 2)

        # Eyes.
        open_h = max(1.5, 17 * (1 - blink))
        for side in (-1, 1):
            ex, ey = 55 * side, -25
            cv2.ellipse(img, P(ex, ey), R(30, open_h), 0, 0, 360, (245, 245, 245), -1, aa, 2)
            if open_h > 4:
                gx, gy = st.gaze[0] * 12, st.gaze[1] * 5
                cv2.circle(img, P(ex + gx, ey + gy), int(min(12, open_h) * S), IRIS, -1, aa, 2)
                cv2.circle(img, P(ex + gx, ey + gy), int(min(6, open_h * 0.5) * S), (20, 20, 20), -1, aa, 2)
            cv2.ellipse(img, P(ex, ey), R(30, open_h), 0, 0, 360, (60, 70, 90), 2, aa, 2)
            # Brows rise with attention / emphasis.
            by = ey - 32 - 10 * st.brow
            cv2.line(img, P(ex - 26, by), P(ex + 26, by - 3 * side), HAIR, 6, aa, 2)

        # Nose.
        cv2.ellipse(img, P(0, 30), R(12, 8), 0, 0, 180, (110, 145, 200), 3, aa, 2)

        # Mouth: open with speech, gentle smile while listening/idle.
        mo = st.mouth
        if mo > 0.06:
            cv2.ellipse(img, P(0, 85), R(32 + 8 * mo, 4 + 24 * mo), 0, 0, 360, MOUTH_IN, -1, aa, 2)
            cv2.ellipse(img, P(0, 85), R(32 + 8 * mo, 4 + 24 * mo), 0, 0, 360, LIP, 5, aa, 2)
        else:
            smile = 8 + 6 * st.listen
            cv2.ellipse(img, P(0, 78), R(36, smile), 0, 10, 170, LIP, 6, aa, 2)
        return img
