"""Speaking without being spoken to: greeting, going on, breaking a silence, and being told to stay quiet."""

import asyncio
import json
import re
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
import websockets

from conductor.app import create_app
from conductor.brain.memory import MemoryStore
from conductor.brain.pipeline import PipelineBrain, _Turn, clean_for_speech, is_pass
from conductor.brain.tools import Toolbox
from conductor.config import Persona, Settings
from conductor.protocol import MIC_AUDIO, pack_client_binary
from fake_openai import FakeOpenAI
from test_pipeline_brain import LOUD, QUIET, _events_until_listen, _say

SILENT = {"greeting": False, "max_extra_turns": 0, "idle_after_s": 0}


@pytest.fixture()
def fake():
    f = FakeOpenAI()
    f.start()
    yield f
    f.stop()


def _brain(fake: FakeOpenAI, tmp_path=None, **pipeline) -> PipelineBrain:
    s = Settings(token="t", brain="pipeline", llm_base_url=fake.base, stt_base_url=fake.base, tts_base_url=fake.base,
                 agent_dir=str(tmp_path / "files") if tmp_path else "",
                 memory_file=str(tmp_path / "memory.json") if tmp_path else "")
    return PipelineBrain(s, Persona(system_prompt="You are Xev.", pipeline={
        "turn_silence_ms": 400, "memory": False, **SILENT, **pipeline}))


async def _silence(brain: PipelineBrain, seconds: float) -> None:
    """Silence passes (as fast as the test can feed it), letting any turn she starts finish."""
    for _ in range(int(seconds * 5)):
        brain.feed_audio(QUIET)
        await asyncio.sleep(0)
        if brain._reply_active():
            await asyncio.wait([brain._reply])


def _captions(brain: PipelineBrain) -> str:
    out = []
    while not brain.events.empty():
        ev = brain.events.get_nowait()
        if ev.kind == "text":
            out.append(ev.text)
    return "".join(out)


def _last_user(request: dict) -> str:
    content = request["messages"][-1]["content"]
    return content if isinstance(content, str) else content[0]["text"]


def test_quiet_mark_is_recognised_and_never_spoken():
    for text in ("[quiet]", " [Quiet]\n", "(quiet)", "*stays quiet*", "Quiet.", "[quiet] I'll wait."):
        assert is_pass(text), text
    for text in ("Quiet night, isn't it?", "So, about that silence...", "Hello!"):
        assert not is_pass(text), text
    assert clean_for_speech("Okay. [quiet]") == "Okay."


def test_greets_once_when_the_call_goes_live(fake):
    fake.reply = "Hey you! Good to see you again."

    async def main():
        brain = _brain(fake, greeting=True)
        await brain.start()
        assert not fake.chat_requests  # not before the call is live
        await _silence(brain, 30)
        said = _captions(brain)
        await brain.close()
        return brain, said

    brain, said = asyncio.run(main())
    assert said == "Hey you! Good to see you again."
    assert len(fake.chat_requests) == 1 and _last_user(fake.chat_requests[0]).startswith("[Call note: the call just connected")
    assert "[Call note:" in fake.chat_requests[0]["messages"][0]["content"]  # explained in her instructions
    assert [m["role"] for m in brain.history] == ["user", "assistant"] and brain.turns == 0


def test_no_greeting_when_you_speak_first(fake):
    fake.first_token_delay = 0.3

    async def main():
        brain = _brain(fake, greeting=True)
        await brain.start()
        for _ in range(3):
            brain.feed_audio(LOUD)  # you're already talking when the call goes live
        for _ in range(4):
            brain.feed_audio(QUIET)
        await _events_until_listen(brain)
        await _silence(brain, 5)
        await brain.close()

    asyncio.run(main())
    assert [_last_user(r) for r in fake.chat_requests] == ["hi there"]


def test_goes_on_while_you_stay_silent_up_to_the_limit(fake):
    fake.script = [{"content": "So there was this lighthouse."}, {"content": "The keeper had a parrot."},
                   {"content": "And the parrot knew the way home."}, {"content": "One too many."}]

    async def main():
        brain = _brain(fake, max_extra_turns=2)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        await _silence(brain, 20)
        said = _captions(brain)
        await brain.close()
        return brain, said

    brain, said = asyncio.run(main())
    assert said == "The keeper had a parrot.And the parrot knew the way home."
    assert len(fake.chat_requests) == 3 and brain.own_turns == 2 and brain.turns == 1
    assert "they stayed silent, so you went on" in brain.history[2]["content"]


def test_does_not_talk_past_her_own_question_or_when_she_is_done(fake):
    async def run(first: str, then: str) -> int:
        fake.chat_requests.clear()
        fake.script = [{"content": first}, {"content": then}]
        brain = _brain(fake, max_extra_turns=2)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        await _silence(brain, 20)
        assert _captions(brain) == ""
        assert len(brain.history) == 2  # a declined turn leaves no trace
        await brain.close()
        return len(fake.chat_requests)

    assert asyncio.run(run("I love that. What made you pick it?", "unused")) == 1  # not even asked to go on
    assert asyncio.run(run("That's all there is to it.", "[quiet]")) == 2  # asked, and she was done


def test_breaks_a_silence_with_growing_waits(fake):
    fake.script = [{"content": "Nice to meet you."}, {"content": "I keep thinking about that boat."}, {"content": "[quiet]"}]

    async def main():
        brain = _brain(fake, idle_after_s=10, idle_max=2)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        await _silence(brain, 8)
        assert len(fake.chat_requests) == 1
        await _silence(brain, 3)
        assert _captions(brain) == "I keep thinking about that boat."
        await _silence(brain, 18)
        assert len(fake.chat_requests) == 2  # the second wait is twice as long
        await _silence(brain, 3)
        assert len(fake.chat_requests) == 3
        await _silence(brain, 200)
        assert len(fake.chat_requests) == 3  # idle_max reached: quiet until you speak
        await _say(brain)
        await _events_until_listen(brain)
        await _silence(brain, 12)
        assert len(fake.chat_requests) == 5  # you spoke, so it starts over
        await brain.close()

    asyncio.run(main())
    assert re.search(r"they last said something \d+ seconds ago", _last_user(fake.chat_requests[1]))


def test_stays_out_of_it_while_muted(fake):
    async def main():
        brain = _brain(fake, idle_after_s=10)
        await brain.start()
        brain.muted = True
        await _silence(brain, 60)
        assert not fake.chat_requests
        brain.muted = False
        await _silence(brain, 11)
        await brain.close()

    asyncio.run(main())
    assert len(fake.chat_requests) == 1


def test_told_to_stay_quiet_until_told_otherwise(fake, tmp_path):
    def quiet(on: bool) -> dict:
        return {"tool_calls": [{"name": "stay_quiet", "arguments": {"quiet": on}}]}

    fake.script = [quiet(True), {"content": "Sure, I'll be here."}, {"content": "Still here."},
                   quiet(False), {"content": "Great, I missed talking."}, {"content": "So, about that boat."}]

    async def main():
        brain = _brain(fake, tmp_path, idle_after_s=10, max_extra_turns=1, idle_max=1)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        await _silence(brain, 300)
        assert len(fake.chat_requests) == 2  # neither went on nor broke the silence
        await _say(brain)  # she still answers you, and that doesn't end it
        await _events_until_listen(brain)
        await _silence(brain, 300)
        assert len(fake.chat_requests) == 3
        await _say(brain)
        await _events_until_listen(brain)
        await _silence(brain, 3)
        assert _captions(brain) == "So, about that boat."
        await brain.close()

    asyncio.run(main())


def test_waits_for_your_answer_to_a_permission_question(fake, tmp_path):
    fake.script = [{"tool_calls": [{"name": "run_command", "arguments": {"command": "echo hi"}}]},
                   {"content": "I'd need your okay to run echo hi."}]

    async def main():
        brain = _brain(fake, tmp_path, idle_after_s=10, max_extra_turns=2)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        await _silence(brain, 100)
        await brain.close()

    asyncio.run(main())
    assert len(fake.chat_requests) == 2  # no own turns while the question is open


def test_own_turns_cannot_act_even_with_standing_permission(tmp_path):
    memory = MemoryStore(tmp_path / "memory.json")
    memory.add_permission("run_commands")
    box = Toolbox(["run_command", "write_file", "get_time"], memory, None, folder=tmp_path / "files")
    box.begin_turn("yes", 0)

    async def main():
        assert "isn't available" in await box.run("run_command", '{"command": "echo hi"}', own_turn=True)
        assert "isn't available" in await box.run("write_file", '{"path": "a.txt", "content": "x"}', own_turn=True)
        assert (await box.run("get_time", "{}", own_turn=True)).startswith("It is")
        assert (await box.run("run_command", '{"command": "echo hi"}')).startswith("exit code 0")

    asyncio.run(main())
    assert not (tmp_path / "files" / "a.txt").exists()


# ---------------------------------------------------------------- interrupting speech that is still playing
def test_heard_text_counts_only_what_was_played():
    turn = _Turn()
    turn.sentences = [["First one here.", 2.0], ["Second one is longer.", 2.0]]
    assert turn.heard_text() == "First one here. Second one is longer."
    turn.unplayed_s = 1.0
    assert turn.heard_text() == "First one here. Second one"
    turn.unplayed_s = 4.0
    assert turn.heard_text() == ""


def _play(brain: PipelineBrain) -> None:
    brain.unplayed_s = sum(s for _t, s in brain._turn.sentences)


def test_interrupting_a_finished_reply_that_is_still_playing(fake):
    fake.reply = "This is the first sentence. And this is the second sentence."

    async def main():
        brain = _brain(fake)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        assert not brain._reply_active()
        brain.unplayed_s = brain._turn.sentences[1][1]  # you've heard the first sentence so far
        for _ in range(4):
            brain.feed_audio(LOUD)
        kinds = []
        while not brain.events.empty():
            kinds.append(brain.events.get_nowait().kind)
        await brain.close()
        return brain, kinds

    brain, kinds = asyncio.run(main())
    assert kinds == ["interrupt"] and brain.interruptions == 1
    assert brain.history[-1]["content"] == "This is the first sentence. …"


@pytest.mark.parametrize("words, stops", [("mm-hm", False), ("stop", True), ("Okay, wait.", True)])
def test_short_interjections(fake, words, stops):
    async def main():
        brain = _brain(fake, interrupt_ms=2000)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        _play(brain)
        brain.unplayed_s += 5
        fake.transcript = words
        for _ in range(3):
            brain.feed_audio(LOUD)
        for _ in range(3):
            brain.feed_audio(QUIET)
        await asyncio.sleep(0.5)
        await brain.close()
        return brain

    brain = asyncio.run(main())
    assert brain.interruptions == int(stops)
    assert len(fake.chat_requests) == (2 if stops else 1)  # "stop" gets an answer, "mm-hm" doesn't


def test_force_listen_confirms_even_when_nothing_runs(fake):
    brain = _brain(fake)
    brain.force_listen()
    assert brain.events.get_nowait().kind == "listen"  # else the session would ignore her next 3 seconds


# ---------------------------------------------------------------- through the real Conductor
def test_call_greets_and_stops_when_talked_over_while_playing(fake, tmp_path):
    fake.reply = "Hello there, so good to see you. " + "I have been thinking about that old boat. " * 2
    fake.tts_seconds_per_word = 0.25  # ~6 s of speech, generated at once and then played in real time
    persona = tmp_path / "persona.yaml"
    persona.write_text("pipeline: {max_extra_turns: 0, idle_after_s: 0, memory: false}\n", "utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    settings = Settings(token="t", port=port, brain="pipeline", face="mock", persona_path=persona,
                        llm_base_url=fake.base, stt_base_url=fake.base, tts_base_url=fake.base)
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    time.sleep(0.3)

    async def main() -> list[tuple[float, str]]:
        seen: list[tuple[float, str]] = []
        async with websockets.connect(f"ws://127.0.0.1:{port}/session?token=t", max_size=None) as ws:
            await ws.send(json.dumps({"type": "hello", "client_version": "t", "camera_fps": 2, "audio_in_rate": 16000}))
            while json.loads(await ws.recv())["type"] != "ready":
                pass
            start, t_ms = time.monotonic(), 0
            while (el := time.monotonic() - start) < 7:
                tone = 0.25 * np.sin(2 * np.pi * 220 * (np.arange(320) + t_ms * 16) / 16000) * 32767
                pcm = (tone if 3.0 < el < 4.0 else np.zeros(320)).astype("<i2")  # quiet, then talk over her at 3 s
                await ws.send(pack_client_binary(MIC_AUDIO, t_ms, pcm.tobytes()))
                t_ms += 20
                try:
                    while True:
                        msg = await asyncio.wait_for(ws.recv(), 0.001)
                        if isinstance(msg, str):
                            data = json.loads(msg)
                            seen.append((time.monotonic() - start, data["type"]))
                except asyncio.TimeoutError:
                    pass
                await asyncio.sleep(max(0, start + t_ms / 1000 - time.monotonic()))
        return seen

    try:
        seen = asyncio.run(main())
    finally:
        server.should_exit = True
    captions = [t for t, kind in seen if kind == "caption"]
    flushes = [t for t, kind in seen if kind == "flush"]
    assert captions and captions[0] < 2.5  # she spoke first, before any sound from the user
    assert len(flushes) == 1 and 3.3 < flushes[0] < 4.2  # stopped once, mid-playback
    assert any(t > flushes[0] + 0.5 for t in captions)  # and then answered
    said = fake.chat_requests[1]["messages"]
    assert said[-2]["content"].endswith("…") and len(said[-2]["content"]) < len(fake.reply) - 20  # knows it was cut off
