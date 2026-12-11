"""Prepare custom portraits for AVTR-1.

AVTR-1 picks its compositing path from the portrait file (avatar_loader.py + putback.py):

* RGBA (has an alpha channel) → every frame, MODNet estimates a matte and the head is composited
  over the configured background. On some portraits (pale skin on a white background, the open
  mouth) the matte is wrong and the background bleeds into the face (seen on the pod).
* RGB → ``no_matting``: alpha is 1 everywhere and the portrait's own pixels are the background.

Since our background never moves, compositing the portrait onto it *once* gives the same picture
without per-frame matting, so nothing can bleed. This module does that, without AVTR-1 imports so
it is testable anywhere.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def prepare_portrait(
    path: Path,
    out_hw: tuple[int, int],
    background: Path | None,
    cache_dir: Path,
) -> tuple[Path, list[str]]:
    """Return (portrait path to give AVTR-1, notes for the log).

    The returned file keeps the original stem (AVTR-1 uses it as the avatar id) and, if present,
    the ``{stem}.pbmask.png`` mask is copied next to it.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"persona avatar portrait not readable: {path}")
    notes: list[str] = []
    h, w = img.shape[:2]
    out_h, out_w = out_hw
    if abs(w / h - out_w / out_h) > 0.02:
        notes.append(
            f"portrait is {w}x{h} but the face renders at {out_w}x{out_h}: AVTR-1 stretches it to fit, "
            f"so crop it to a {out_w}:{out_h} aspect ratio to avoid a distorted face"
        )

    if img.ndim == 2 or img.shape[2] == 1:  # greyscale: AVTR-1's loader can't read it
        rgb = cv2.cvtColor(img.reshape(h, w), cv2.COLOR_GRAY2BGR)
        notes.append("greyscale portrait converted to colour")
    elif img.shape[2] == 4:
        if img.dtype != np.uint8:
            img = (img / 257).astype(np.uint8)  # 16-bit PNG
        alpha = img[:, :, 3:].astype(np.float32) / 255.0
        fg = img[:, :, :3].astype(np.float32)
        if float(alpha.min()) >= 254.5 / 255:
            rgb = img[:, :, :3]
            notes.append("portrait had an (unused) transparency channel; removed it so AVTR-1 skips per-frame matting")
        else:
            bg_img = cv2.imread(str(background), cv2.IMREAD_COLOR) if background is not None else None
            if bg_img is None:
                bg = np.full_like(fg, 255.0)
                bg_name = "white"
            else:
                bg = cv2.resize(bg_img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
                bg_name = Path(background).stem  # type: ignore[arg-type]
            rgb = np.clip(fg * alpha + bg * (1.0 - alpha) + 0.5, 0, 255).astype(np.uint8)
            notes.append(
                f"transparent portrait flattened onto background '{bg_name}' so AVTR-1 skips per-frame "
                "matting (no background bleeding into the face)"
            )
    else:
        return path, notes  # already RGB: nothing to do

    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{path.stem}.png"
    if not cv2.imwrite(str(out), rgb):
        raise OSError(f"could not write flattened portrait to {out}")
    mask = path.parent / f"{path.stem}.pbmask.png"
    if mask.is_file():
        shutil.copyfile(mask, cache_dir / mask.name)
    return out, notes
