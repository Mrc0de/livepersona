import asyncio
import base64

import numpy as np

from conductor.brain.minicpm import MiniCPMBrain
from conductor.config import Persona, Settings
from fake_minicpm import FakeWorker


def _loud(n=3200):
    t = np.arange(n) / 16000
    return (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


async def _collect(brain, kinds, timeout=5.0):
    got = []
    deadline = asyncio.get_running_loop().time() + timeout
    while not all(k in [e.kind for e in got] for k in kinds):
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0, f"timed out; got {[e.kind for e in got]}"
        got.append(await asyncio.wait_for(brain.events.get(), remaining))
    return got


def test_voice_ref_missing_falls_back_and_config_defaults():
    async def main():
        worker = FakeWorker()
        port = await worker.start()
        settings = Settings(token="t", brain_url=f"ws://127.0.0.1:{port}/v1/worker/duplex")
        brain = MiniCPMBrain(settings, Persona(voice_ref="/nope/missing.wav"))
        await brain.start()
        assert "voice" not in worker.inits[0]  # missing file → default voice, not a failed session
        assert worker.inits[0]["config"] == {"length_penalty": 1.05}
        await brain.close()
        await worker.stop()

    asyncio.run(main())


def test_bridge_protocol_and_rollover(tmp_path):
    voice = tmp_path / "me.wav"
    voice.write_bytes(b"RIFF")

    async def main():
        worker = FakeWorker()
        worker.close_after_units = 4
        port = await worker.start()
        settings = Settings(token="t", brain_url=f"ws://127.0.0.1:{port}/v1/worker/duplex", brain_frame_every=1)
        persona = Persona(system_prompt="You are a test.", voice_ref=str(voice),
                          brain={"text_repetition_penalty": 1.3, "temperature": 0.6})
        brain = MiniCPMBrain(settings, persona)
        await brain.start()
        assert worker.inits[0]["system_prompt"] == "You are a test."
        assert worker.inits[0]["voice"] == {"ref_audio_path": str(voice)}
        # persona.yaml `brain:` overrides the defaults key by key
        assert worker.inits[0]["config"] == {"length_penalty": 1.05, "text_repetition_penalty": 1.3, "temperature": 0.6}

        jpeg = b"\xff\xd8fakejpeg"
        brain.set_camera_frame(jpeg)
        for _ in range(5):  # one 1 s unit of loud audio
            brain.feed_audio(_loud())
        await asyncio.sleep(0.05)  # the session loop yields between 200 ms ticks
        for _ in range(5):
            brain.feed_audio(np.zeros(3200, np.float32))
        events = await _collect(brain, ["listen", "text", "audio"])
        unit = worker.units[0]
        assert len(base64.b64decode(unit["audio"])) == 16000 * 4
        assert base64.b64decode(unit["video_frames"][0]) == jpeg
        assert "video_frames" not in worker.units[1]  # no new frame since the last unit
        audio_ev = next(e for e in events if e.kind == "audio")
        assert audio_ev.audio.size == 24000 and audio_ev.audio.dtype == np.float32

        # The fake closes after 4 units (like the gateway's 300 s cap) -> seamless rollover.
        for _ in range(15):
            brain.feed_audio(np.zeros(3200, np.float32))
            await asyncio.sleep(0.01)
        for _ in range(100):
            if worker.sessions >= 2 and len(worker.inits) >= 2:
                break
            await asyncio.sleep(0.05)
        assert worker.sessions >= 2
        second_prompt = worker.inits[1]["system_prompt"]
        assert "already in progress" in second_prompt
        # Earlier replies must NOT be quoted: MiniCPM-o reads them back aloud (seen on the pod).
        assert "Hello there." not in second_prompt
        assert brain.rollovers == 1
        await asyncio.sleep(0.2)
        statuses = []
        while not brain.events.empty():
            ev = brain.events.get_nowait()
            if ev.kind == "status":
                statuses.append(ev.state)
        # The app should see "rollover" → "live", never "connecting_brain" (looked like a reconnect).
        assert "connecting_brain" not in statuses and statuses[-2:] == ["rollover", "live"], statuses
        await brain.close()
        await worker.stop()

    asyncio.run(main())


def test_slow_brain_is_capped_and_vision_thinned():
    """A brain slower than real time must not accumulate a backlog (that dropped sessions on the pod)."""
    from conductor.brain.minicpm import MAX_IN_FLIGHT

    async def main():
        worker = FakeWorker()
        worker.step_s = 0.25  # each unit takes 0.25 s to "compute"...
        port = await worker.start()
        settings = Settings(token="t", brain_url=f"ws://127.0.0.1:{port}/v1/worker/duplex", brain_frame_every=1)
        brain = MiniCPMBrain(settings, Persona())
        await brain.start()
        max_in_flight = 0
        for i in range(60):  # ...but units arrive every 0.1 s (2.5x faster than it can keep up)
            brain.set_camera_frame(b"\xff\xd8frame%d" % i)
            for _ in range(5):
                brain.feed_audio(np.zeros(3200, np.float32))
            max_in_flight = max(max_in_flight, brain._last_sent_id - brain._last_answered_id)
            await asyncio.sleep(0.1)
        assert brain._echo_seen
        assert max_in_flight <= MAX_IN_FLIGHT, max_in_flight
        assert brain.dropped_units > 20  # stale audio dropped instead of queued
        assert brain.units_sent - brain.units_answered <= MAX_IN_FLIGHT
        # The fake reports wall_clock_ms = 250 here, under the slow threshold: frames on every unit.
        assert not brain._thin_frames
        assert all("video_frames" in u for u in worker.units[1:])
        await brain.close()
        await worker.stop()

    asyncio.run(main())


def test_vision_thinned_when_steps_exceed_one_second():
    async def main():
        worker = FakeWorker()
        worker.step_s = 1.2  # slower than real time, like the 5090 without torch.compile
        port = await worker.start()
        settings = Settings(token="t", brain_url=f"ws://127.0.0.1:{port}/v1/worker/duplex", brain_frame_every=1)
        brain = MiniCPMBrain(settings, Persona())
        await brain.start()
        # Pretend six slow steps were already measured.
        for ms in (1150, 1210, 1180, 1300, 1120, 1190):
            brain._on_delta({"kind": "listen", "metrics": {"wall_clock_ms": ms}})
        assert brain._thin_frames
        with_frames = 0
        for i in range(6):
            brain.set_camera_frame(b"\xff\xd8f%d" % i)
            for _ in range(5):
                brain.feed_audio(np.zeros(3200, np.float32))
            with_frames += "video_frames" in brain._send_q[-1]["input"]
        assert with_frames == 3  # every other unit
        await brain.close()
        await worker.stop()

    asyncio.run(main())


def test_session_renewed_before_conversation_memory_limit():
    """MiniCPM-o's KV cache grows all session; on the shared 5090 it ran the GPU out of memory."""

    async def main():
        worker = FakeWorker()
        worker.kv_per_unit = 1000  # reported kv_cache_length = units * 1000
        port = await worker.start()
        settings = Settings(token="t", brain_url=f"ws://127.0.0.1:{port}/v1/worker/duplex", brain_max_kv=3000)
        brain = MiniCPMBrain(settings, Persona())
        await brain.start()
        for _ in range(8):  # 8 s of (quiet) input
            for _ in range(5):
                brain.feed_audio(np.zeros(3200, np.float32))
            await asyncio.sleep(0.25)
        for _ in range(80):
            if worker.sessions >= 2 and brain._ws_ready.is_set():
                break
            await asyncio.sleep(0.05)
        assert brain.kv_rollovers >= 1 and worker.sessions >= 2
        assert brain.max_kv_seen >= 2550  # renewed at a quiet moment from 85 % of the limit
        assert brain.kv_len < 3000  # fresh session starts small again
        await brain.close()
        await worker.stop()

    asyncio.run(main())


def test_frames_sent_every_other_second_by_default():
    """Camera frames dominate the brain's memory growth; by default only every 2nd unit carries one."""
    brain = MiniCPMBrain(Settings(token="t", brain_url="ws://127.0.0.1:1/x"), Persona())
    with_frames = 0
    for i in range(6):
        brain.set_camera_frame(b"\xff\xd8f%d" % i)
        for _ in range(5):
            brain.feed_audio(np.zeros(3200, np.float32))
        with_frames += "video_frames" in brain._send_q[-1]["input"]
    assert with_frames == 3
    brain._thin_frames = True  # brain behind real time: twice as sparse again
    with_frames = 0
    for i in range(8):
        brain.set_camera_frame(b"\xff\xd8g%d" % i)
        for _ in range(5):
            brain.feed_audio(np.zeros(3200, np.float32))
        with_frames += "video_frames" in brain._send_q[-1]["input"]
    assert with_frames == 2
