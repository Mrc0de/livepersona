"""Pipeline brain phase C: memory file, tool calls (memory, time, web search), end-of-call summaries."""

import asyncio
import json

import pytest

from conductor.brain.memory import MemoryStore
from conductor.brain.pipeline import PipelineBrain
from conductor.config import Persona, Settings
from fake_openai import FakeOpenAI
from test_pipeline_brain import _events_until_listen, _say


@pytest.fixture()
def fake():
    f = FakeOpenAI()
    f.start()
    yield f
    f.stop()


def _brain(fake: FakeOpenAI, memory_file, searched: list | None = None, **pipeline) -> PipelineBrain:
    s = Settings(token="t", brain="pipeline", llm_base_url=fake.base, stt_base_url=fake.base,
                 tts_base_url=fake.base, memory_file=str(memory_file))
    brain = PipelineBrain(s, Persona(name="Elena", system_prompt="You are Elena.",
                                     pipeline={"turn_silence_ms": 400, "greeting": False, "max_extra_turns": 0,
                                               "idle_after_s": 0, **pipeline}))

    def search(query: str, n: int) -> list[dict]:
        if searched is not None:
            searched.append(query)
        return [{"title": "Forecast", "snippet": "Sunny, 24 C", "url": "https://example.com/weather"}]

    brain.set_search(search)
    return brain


def _captions(events) -> str:
    return "".join(e.text for e in events if e.kind == "text")


# ---------------------------------------------------------------- the memory file
def test_memory_store(tmp_path):
    path = tmp_path / "memory.json"
    m = MemoryStore(path)
    assert "first call" in m.prompt_section()
    assert m.remember("Their dog is called Biscuit.") == "Remembered."
    assert m.remember("their dog is called biscuit.") == "Already remembered."
    m.remember("They work night shifts as a nurse.")
    m.add_call("We talked about Biscuit's visit to the vet.")

    assert m.recall("what is the dog's name")[0].endswith("Their dog is called Biscuit.")
    assert any("vet" in r for r in m.recall("vet visit"))
    assert m.recall("spaceships") == []
    section = m.prompt_section()
    assert "Biscuit" in section and "nurse" in section and "Your last calls" in section

    again = MemoryStore(path)  # a new call reads the same file
    assert again.counts() == (2, 1)
    assert again.forget("unrelated pizza") == []
    assert again.forget("the dog Biscuit") == ["Their dog is called Biscuit."]
    assert [x["text"] for x in json.loads(path.read_text("utf-8"))["memories"]] == ["They work night shifts as a nurse."]

    path.write_text("{not json", "utf-8")  # a damaged file is set aside, never crashes a call
    assert MemoryStore(path).counts() == (0, 0)
    assert list(tmp_path.glob("memory.json.unreadable-*"))


def test_prompt_keeps_newest_notes_when_long(tmp_path):
    m = MemoryStore(tmp_path / "m.json")
    for i in range(50):
        m.remember(f"Fact number {i} about them, padded out to a reasonable length.")
    section = m.prompt_section(max_chars=700)
    assert "Fact number 49" in section and "Fact number 0 " not in section and "use recall" in section


# ---------------------------------------------------------------- tools in a call
def test_web_search_round_trip(fake, tmp_path):
    fake.script = [
        {"content": "Let me look that up.", "tool_calls": [{"name": "web_search", "arguments": {"query": "weather tomorrow"}}]},
        {"content": "It looks sunny tomorrow, about twenty four degrees."},
    ]
    searched: list[str] = []

    async def main():
        brain = _brain(fake, tmp_path / "memory.json", searched)
        await brain.start()
        await _say(brain)
        events = await _events_until_listen(brain)
        await brain.close()
        return brain, events

    brain, events = asyncio.run(main())
    assert _captions(events) == "Let me look that up. It looks sunny tomorrow, about twenty four degrees."
    assert searched == ["weather tomorrow"]
    first, second = fake.chat_requests
    # no folder configured here, so no file/command/permission tools
    assert {t["function"]["name"] for t in first["tools"]} == {"remember", "recall", "forget", "get_time",
                                                               "web_search", "fetch_page", "view_image"}
    assert first["tool_choice"] == "auto"
    system = first["messages"][0]["content"]
    assert "This call started on" in system and "first call" in system and "web_search" in system
    asked, answered = second["messages"][-2:]
    assert asked["role"] == "assistant" and asked["content"] == "Let me look that up. "
    assert asked["tool_calls"][0]["function"] == {"name": "web_search", "arguments": json.dumps({"query": "weather tomorrow"})}
    assert answered == {"role": "tool", "tool_call_id": asked["tool_calls"][0]["id"],
                        "content": "Forecast\nSunny, 24 C\nhttps://example.com/weather"}
    # the tool step stays in the conversation (result shortened), then her final words
    assert [m["role"] for m in brain.history] == ["user", "assistant", "tool", "assistant"]
    assert brain.history[2]["content"] == answered["content"]
    assert brain.history[-1]["content"] == "It looks sunny tomorrow, about twenty four degrees."


def test_she_remembers_across_calls(fake, tmp_path):
    path = tmp_path / "memory.json"
    fake.script = [
        {"tool_calls": [{"name": "remember", "arguments": {"fact": "Their dog is called Biscuit."}}]},
        {"content": "Biscuit is such a cute name!"},
    ]
    fake.summary = "We talked about their dog Biscuit. Ask how the vet visit went."

    async def first_call():
        brain = _brain(fake, path)
        await brain.start()
        await _say(brain)
        one = await _events_until_listen(brain)
        await _say(brain)
        await _events_until_listen(brain)
        await brain.close()
        assert brain.summary_task is not None
        await brain.summary_task  # written in the background after the call
        return one

    one = asyncio.run(first_call())
    assert _captions(one) == "Biscuit is such a cute name!"
    data = json.loads(path.read_text("utf-8"))
    assert [m["text"] for m in data["memories"]] == ["Their dog is called Biscuit."]
    assert data["calls"][-1]["summary"] == fake.summary
    (summary_req,) = fake.summary_requests
    assert "Them: hi there" in summary_req["messages"][1]["content"]
    assert "You: Biscuit is such a cute name!" in summary_req["messages"][1]["content"]

    async def second_call():
        brain = _brain(fake, path)
        await brain.start()
        await _say(brain)
        await _events_until_listen(brain)
        await brain.close()

    asyncio.run(second_call())
    system = fake.chat_requests[-1]["messages"][0]["content"]
    assert "Their dog is called Biscuit." in system and "Ask how the vet visit went." in system


def test_tools_refused_means_no_tools_for_the_call(fake, tmp_path, caplog):
    fake.reject_tools = True
    fake.reply = "Nice to meet you."

    async def main():
        brain = _brain(fake, tmp_path / "memory.json")
        await brain.start()
        for _ in range(2):
            await _say(brain)
            events = await _events_until_listen(brain)
            assert _captions(events) == "Nice to meet you."
        await brain.close()
        return brain

    with caplog.at_level("WARNING"):
        brain = asyncio.run(main())
    assert brain.tools_ok is False and "refused tool calling" in caplog.text
    assert ["tools" in r for r in fake.chat_requests] == [True, False, False]


def test_tool_rounds_are_capped(fake, tmp_path):
    get_time = {"tool_calls": [{"name": "get_time", "arguments": {}}]}
    fake.script = [get_time, get_time, {"content": "It's a quarter past three."}]

    async def main():
        brain = _brain(fake, tmp_path / "memory.json", max_tool_rounds=2, memory=False)
        await brain.start()
        await _say(brain)
        events = await _events_until_listen(brain)
        await brain.close()
        return brain, events

    brain, events = asyncio.run(main())
    assert _captions(events) == "It's a quarter past three."
    assert ["tools" in r for r in fake.chat_requests] == [True, True, False]  # last round must answer
    assert {t["function"]["name"] for t in fake.chat_requests[0]["tools"]} == {"get_time", "web_search", "fetch_page",
                                                                                    "view_image"}
    assert fake.chat_requests[2]["messages"][-1]["content"].startswith("It is ")
    assert brain.summary_task is None and not (tmp_path / "memory.json").exists()  # memory off: nothing written
