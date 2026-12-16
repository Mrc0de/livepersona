"""Pipeline brain (speech-to-text -> OpenAI-compatible LLM -> TTS) against a fake OpenAI server."""

import asyncio
import base64
import io
import wave

import numpy as np
import pytest

from conductor.brain.base import BrainUnavailable
from conductor.brain.pipeline import SPOKEN_STYLE, PipelineBrain, ThinkFilter, clean_for_speech, split_sentence
from conductor.config import Persona, Settings
from fake_openai import FakeOpenAI

LOUD = (0.2 * np.sin(2 * np.pi * 220 * np.arange(3200) / 16000)).astype(np.float32)  # 200 ms
QUIET = np.zeros(3200, np.float32)


# ---------------------------------------------------------------- text helpers
def test_think_filter_handles_split_tags():
    f = ThinkFilter()
    out = "".join(f.feed(p) for p in ["<thi", "nk>reasoning here</th", "ink>Hello", " there.", "<think>more</think> Bye"])
    assert out + f.flush() == "Hello there. Bye"
    g = ThinkFilter()
    assert g.feed("No tags at all, a < b.") + g.flush() == "No tags at all, a < b."


def test_split_sentence_and_cleaning():
    assert split_sentence("Hi") is None
    assert split_sentence("Hello there! How are") == ("Hello there! ", "How are")
    assert split_sentence("Ok. Yes") is None  # too short to stand alone
    long = "word " * 60
    first, rest = split_sentence(long)
    assert first and rest and len(first) <= 221
    assert clean_for_speech("*smiles* **Sure** - here's #1 😀 thing") == "Sure - here's 1 thing"
    assert clean_for_speech("## Title\n- first point\n2) second") == "Title first point second"


# ---------------------------------------------------------------- the brain
@pytest.fixture()
def fake():
    f = FakeOpenAI()
    f.start()
    yield f
    f.stop()


def _brain(fake: FakeOpenAI, **pipeline) -> PipelineBrain:
    s = Settings(token="t", brain="pipeline", llm_base_url=fake.base, stt_base_url=fake.base, tts_base_url=fake.base)
    # Memory, tools and speaking up off unless a test turns them on (covered in test_pipeline_memory.py,
    # test_agent_tools.py and test_speaking_up.py).
    persona = Persona(system_prompt="You are Elena.",
                      pipeline={"turn_silence_ms": 400, "memory": False, "tools": [], "greeting": False,
                                "max_extra_turns": 0, "idle_after_s": 0, **pipeline})
    return PipelineBrain(s, persona)


async def _say(brain: PipelineBrain, loud_s: float = 0.6, quiet_s: float = 0.8) -> None:
    for _ in range(3):
        brain.feed_audio(QUIET)
    for _ in range(int(loud_s * 5)):
        brain.feed_audio(LOUD)
        await asyncio.sleep(0)
    for _ in range(int(quiet_s * 5)):
        brain.feed_audio(QUIET)
        await asyncio.sleep(0)


async def _events_until_listen(brain: PipelineBrain, timeout: float = 10.0) -> list:
    out = []
    while True:
        ev = await asyncio.wait_for(brain.events.get(), timeout)
        out.append(ev)
        if ev.kind == "listen":
            return out


def test_full_turn(fake):
    fake.transcript = "what can you see"
    fake.reply = "<think>let me think</think>Hello there! I can see you. How are you today?"

    async def main():
        brain = _brain(fake)
        await brain.start()
        assert brain.model == "fake-llm"  # taken from /models when not configured
        await _say(brain)
        events = await _events_until_listen(brain)
        await brain.close()
        return brain, events

    brain, events = asyncio.run(main())
    kinds = [e.kind for e in events if e.kind != "status"]
    assert kinds[0] == "text" and kinds[-1] == "listen"
    captions = "".join(e.text for e in events if e.kind == "text")
    assert captions == "Hello there! I can see you. How are you today?"  # no <think> leak, sentence by sentence
    audio = np.concatenate([e.audio for e in events if e.kind == "audio"])
    words = len(captions.split())
    assert abs(audio.size - int(24000 * fake.tts_seconds_per_word) * words) <= 24000 * 0.08 * 3  # every sentence spoken
    assert [r["input"] for r in fake.tts_requests] == ["Hello there!", "I can see you.", "How are you today?"]

    (stt,) = fake.stt_requests
    with wave.open(io.BytesIO(stt["wav"])) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        assert 0.5 < w.getnframes() / 16000 < 1.5  # the utterance, trailing silence mostly trimmed
    (chat,) = fake.chat_requests
    assert chat["stream"] is True and chat["model"] == "fake-llm"
    assert chat["messages"][0] == {"role": "system", "content": "You are Elena." + SPOKEN_STYLE}
    assert chat["messages"][-1] == {"role": "user", "content": "what can you see"}
    assert brain.history[-1]["content"] == "Hello there! I can see you. How are you today?"


def test_vision_attaches_latest_frame_only_to_current_turn(fake):
    async def main():
        brain = _brain(fake, vision=True)
        await brain.start()
        brain.set_camera_frame(b"\xff\xd8jpeg-1")
        await _say(brain)
        await _events_until_listen(brain)
        brain.set_camera_frame(b"\xff\xd8jpeg-2")
        await _say(brain)
        await _events_until_listen(brain)
        await brain.close()

    asyncio.run(main())
    second = fake.chat_requests[1]["messages"]
    last = second[-1]["content"]
    assert last[0] == {"type": "text", "text": "hi there"}
    assert last[1]["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8jpeg-2").decode()
    assert second[1] == {"role": "user", "content": "hi there"}  # earlier turn kept as text, no old image


def test_vision_is_default_and_turns_itself_off_for_text_only_models(fake, caplog):
    fake.reject_images = True
    fake.reply = "Sure, tell me more."

    async def main():
        brain = _brain(fake)  # no vision setting: on by default
        await brain.start()
        brain.set_camera_frame(b"\xff\xd8jpeg")
        await _say(brain)
        first = await _events_until_listen(brain)
        brain.set_camera_frame(b"\xff\xd8jpeg")
        await _say(brain)
        second = await _events_until_listen(brain)
        await brain.close()
        return brain, first, second

    with caplog.at_level("WARNING"):
        brain, first, second = asyncio.run(main())
    assert brain.vision_ok is False and "refused the camera image" in caplog.text
    for events in (first, second):  # both turns still answered
        assert "".join(e.text for e in events if e.kind == "text") == "Sure, tell me more."
        assert not [e for e in events if e.kind == "error"]
    kinds = [isinstance(r["messages"][-1]["content"], list) for r in fake.chat_requests]
    assert kinds == [True, False, False]  # image tried once, then text only


def test_interrupt_stops_her_and_remembers_what_was_said(fake):
    fake.reply = " ".join(f"This is sentence number {i}." for i in range(1, 9))
    fake.tts_chunk_delay = 0.05

    async def main():
        brain = _brain(fake)
        await brain.start()
        await _say(brain)
        while (ev := await asyncio.wait_for(brain.events.get(), 10)).kind != "audio":
            pass
        brain.force_listen()
        rest = await _events_until_listen(brain)
        await asyncio.sleep(0.3)
        late = []
        while not brain.events.empty():
            late.append(brain.events.get_nowait())
        await brain.close()
        return brain, rest, late

    brain, rest, late = asyncio.run(main())
    assert brain.interruptions == 1
    assert not [e for e in late if e.kind == "audio"]  # nothing more after she stopped
    assert len(fake.tts_requests) < 8
    said = brain.history[-1]["content"]
    assert said.startswith("This is sentence number 1.") and said.endswith("…")


def test_user_keeps_talking_while_she_thinks(fake):
    fake.first_token_delay = 1.0
    fake.reply = "Got it, all of it."

    async def main():
        brain = _brain(fake)
        await brain.start()
        await _say(brain, loud_s=0.6, quiet_s=0.6)  # pause long enough to end the turn...
        await asyncio.sleep(0.3)                     # ...brain starts thinking...
        await _say(brain, loud_s=0.6, quiet_s=0.8)  # ...and you carry on
        events = await _events_until_listen(brain)
        await brain.close()
        return brain, events

    brain, events = asyncio.run(main())
    assert len(fake.stt_requests) == 2
    assert fake.stt_requests[1]["bytes"] > fake.stt_requests[0]["bytes"]  # second one has both parts
    assert brain.turns == 1 and len(brain.history) == 2
    assert "".join(e.text for e in events if e.kind == "text") == "Got it, all of it."


def test_separate_reasoning_is_never_spoken(fake, caplog):
    fake.reasoning = "The user greets me so I should greet back."
    fake.reply = "Hi! Good to see you."

    async def main():
        brain = _brain(fake)
        await brain.start()
        await _say(brain)
        events = await _events_until_listen(brain)
        fake.reply = ""  # second turn: it only thinks (e.g. ran out of tokens) -> silence + a clear warning
        await _say(brain)
        for _ in range(100):
            await asyncio.sleep(0.05)
            if len(fake.chat_requests) == 2 and "only thought" in caplog.text:
                break
        await brain.close()
        return events

    with caplog.at_level("WARNING"):
        events = asyncio.run(main())
    assert "".join(e.text for e in events if e.kind == "text") == "Hi! Good to see you."
    assert "only thought" in caplog.text and "enable_thinking" in caplog.text


def test_unreachable_llm_is_a_clear_error():
    async def main():
        s = Settings(token="t", brain="pipeline", llm_base_url="http://127.0.0.1:9/v1")
        with pytest.raises(BrainUnavailable, match="cannot reach the LLM"):
            await PipelineBrain(s, Persona()).start()
        with pytest.raises(BrainUnavailable, match="LIVEPERSONA_LLM_BASE_URL"):
            await PipelineBrain(Settings(token="t", brain="pipeline"), Persona()).start()

    asyncio.run(main())


def test_end_to_end_call_through_the_conductor(fake, tmp_path):
    """Real Conductor + mock face in pipeline mode: speak -> captions + lip-synced A/V come back."""
    import json
    import socket
    import threading
    import time

    import uvicorn
    import websockets

    from conductor.app import create_app
    from conductor.protocol import MIC_AUDIO, pack_client_binary, parse_av

    fake.reply = "Nice to see you. What are you up to?"
    fake.tts_seconds_per_word = 0.25  # 9 words -> ~2.25 s of her voice
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    persona = tmp_path / "persona.yaml"
    persona.write_text("pipeline: {greeting: false, max_extra_turns: 0, idle_after_s: 0}\n", "utf-8")
    settings = Settings(token="t", port=port, brain="pipeline", face="mock", persona_path=persona, llm_base_url=fake.base,
                        stt_base_url=fake.base, tts_base_url=fake.base)
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    time.sleep(0.3)

    def mic(loud: bool, t: int) -> bytes:
        pcm = (0.25 * np.sin(2 * np.pi * 220 * (np.arange(320) + t * 16) / 16000) * 32767).astype("<i2") if loud \
            else np.zeros(320, "<i2")
        return pack_client_binary(MIC_AUDIO, t, pcm.tobytes())

    async def main():
        captions, speech_chunks = [], 0
        async with websockets.connect(f"ws://127.0.0.1:{port}/session?token=t", max_size=None) as ws:
            await ws.send(json.dumps({"type": "hello", "client_version": "t", "camera_fps": 2, "audio_in_rate": 16000}))
            start, t_ms = time.monotonic(), 0
            while time.monotonic() - start < 6:
                el = time.monotonic() - start
                await ws.send(mic(0.5 < el < 1.3, t_ms))  # talk for 0.8 s, then listen
                t_ms += 20
                try:
                    while True:
                        msg = await asyncio.wait_for(ws.recv(), 0.001)
                        if isinstance(msg, bytes):
                            _t, audio, frames = parse_av(msg)
                            assert len(frames) == 5
                            speech_chunks += np.abs(np.frombuffer(audio, "<i2")).max() > 3000
                        elif json.loads(msg)["type"] == "caption":
                            captions.append(json.loads(msg))
                except asyncio.TimeoutError:
                    pass
                await asyncio.sleep(max(0, start + t_ms / 1000 - time.monotonic()))
        return captions, speech_chunks

    try:
        captions, speech_chunks = asyncio.run(main())
    finally:
        server.should_exit = True
    assert "".join(c["text"] for c in captions) == "Nice to see you. What are you up to?"
    assert captions[-1]["final"] is True
    assert speech_chunks >= 9  # ~2.25 s of her voice arrived in the A/V stream (200 ms chunks with face frames)
