"""Transparent portraits are flattened onto the background once, so AVTR-1 skips per-frame matting."""

import sys
import types

import cv2
import numpy as np

from conductor.face.avtr1 import Avtr1Face
from conductor.face.portrait import prepare_portrait

OUT = (720, 1280)


def _rgba(h=720, w=1280, alpha=None):
    img = np.zeros((h, w, 4), np.uint8)
    img[:, :, :3] = (10, 20, 200)  # BGR: a red "person"
    img[:, :, 3] = 255 if alpha is None else alpha
    return img


def test_transparent_portrait_composited_onto_background(tmp_path):
    a = np.zeros((720, 1280), np.uint8)
    a[:, :400] = 255  # person on the left, fully transparent on the right, half in the middle
    a[:, 400:800] = 128
    src = tmp_path / "me.png"
    cv2.imwrite(str(src), _rgba(alpha=a))
    cv2.imwrite(str(tmp_path / "me.pbmask.png"), np.full((720, 1280), 255, np.uint8))
    bg = tmp_path / "office.png"
    cv2.imwrite(str(bg), np.full((360, 640, 3), (0, 255, 0), np.uint8))  # green, other size

    out, notes = prepare_portrait(src, OUT, bg, tmp_path / "cache")
    res = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert out.name == "me.png" and out.parent.name == "cache"  # same stem = same avatar id
    assert res.shape == (720, 1280, 3)  # RGB → AVTR-1 takes its no-matting path
    assert tuple(res[10, 100]) == (10, 20, 200)  # opaque: the person
    assert tuple(res[10, 1000]) == (0, 255, 0)  # transparent: the background
    assert abs(int(res[10, 600][1]) - 137) <= 2  # half: 0.502*20 + 0.498*255 ≈ 137 (green channel)
    assert (out.parent / "me.pbmask.png").is_file()  # custom mask kept alongside
    assert any("flattened onto background 'office'" in n for n in notes)


def test_rgb_portrait_is_left_alone(tmp_path):
    src = tmp_path / "me.png"
    cv2.imwrite(str(src), np.full((720, 1280, 3), 99, np.uint8))
    out, notes = prepare_portrait(src, OUT, None, tmp_path / "cache")
    assert out == src and notes == []


def test_opaque_alpha_channel_is_dropped(tmp_path):
    src = tmp_path / "me.png"
    cv2.imwrite(str(src), _rgba())
    out, notes = prepare_portrait(src, OUT, None, tmp_path / "cache")
    assert cv2.imread(str(out), cv2.IMREAD_UNCHANGED).shape == (720, 1280, 3)
    assert "unused" in notes[0]


def test_no_background_means_white_and_aspect_warning(tmp_path):
    src = tmp_path / "square.png"
    cv2.imwrite(str(src), _rgba(800, 800, alpha=np.zeros((800, 800), np.uint8)))
    out, notes = prepare_portrait(src, OUT, None, tmp_path / "cache")
    assert tuple(cv2.imread(str(out))[5, 5]) == (255, 255, 255)
    assert any("stretches" in n for n in notes)


def test_greyscale_portrait_converted(tmp_path):
    src = tmp_path / "grey.png"
    cv2.imwrite(str(src), np.full((720, 1280), 80, np.uint8))
    out, notes = prepare_portrait(src, OUT, None, tmp_path / "cache")
    assert cv2.imread(str(out), cv2.IMREAD_UNCHANGED).shape == (720, 1280, 3)


def test_avtr1_engine_uses_configured_background(tmp_path, monkeypatch):
    bg_dir = tmp_path / "backgrounds"
    bg_dir.mkdir()
    cv2.imwrite(str(bg_dir / "plain_white.png"), np.full((720, 1280, 3), 255, np.uint8))
    cv2.imwrite(str(bg_dir / "minimal_office.png"), np.full((720, 1280, 3), (40, 80, 120), np.uint8))
    fake = types.ModuleType("avtr1_renderer.avtr1_artifact_manager")
    fake.get_artifact_manager = lambda: types.SimpleNamespace(get_artifact_path=lambda name: bg_dir)
    monkeypatch.setitem(sys.modules, "avtr1_renderer", types.ModuleType("avtr1_renderer"))
    monkeypatch.setitem(sys.modules, "avtr1_renderer.avtr1_artifact_manager", fake)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path / "tmp"))

    src = tmp_path / "me.png"
    cv2.imwrite(str(src), _rgba(alpha=np.zeros((720, 1280), np.uint8)))
    face = Avtr1Face(avatar=str(src), background="minimal_office", out_size=OUT)
    out = face._flatten_portrait(src)
    assert tuple(cv2.imread(str(out))[0, 0]) == (40, 80, 120)
    face.background = "does_not_exist"  # falls back like the renderer does
    out = face._flatten_portrait(src)
    assert tuple(cv2.imread(str(out))[0, 0]) == (255, 255, 255)


def test_missing_portrait_falls_back_to_the_default_face(tmp_path, caplog, monkeypatch):
    from conductor import config
    from conductor.config import DEFAULT_PORTRAIT, load_persona

    face = cv2.imread(str(DEFAULT_PORTRAIT), cv2.IMREAD_UNCHANGED)
    assert face.shape == (720, 1280, 3)  # the size AVTR-1 renders, no alpha channel

    persona = tmp_path / "persona.yaml"
    persona.write_text("avatar: face.png\n", "utf-8")
    with caplog.at_level("WARNING"):
        assert load_persona(persona).avatar == str(DEFAULT_PORTRAIT)
    assert "not found" in caplog.text
    (tmp_path / "face.png").write_bytes(b"png")
    assert load_persona(persona).avatar == str((tmp_path / "face.png").resolve())
    persona.write_text("avatar: marcus\n", "utf-8")
    assert load_persona(persona).avatar == "marcus"

    monkeypatch.setattr(config, "DEFAULT_PORTRAIT", tmp_path / "gone.png")
    persona.write_text("avatar: nope.png\n", "utf-8")
    assert load_persona(persona).avatar == "elena"
