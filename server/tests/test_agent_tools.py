"""Agent tools: her folder, shell commands, web pages, and the permission gate around sensitive actions."""

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conductor.brain.memory import MemoryStore
from conductor.brain.pipeline import PipelineBrain
from conductor.brain.tools import Toolbox, html_to_text, protected_reason, said_yes
from conductor.config import Persona, Settings
from fake_openai import FakeOpenAI
from test_pipeline_brain import _events_until_listen, _say

ALL = ["remember", "recall", "forget", "get_time", "web_search", "fetch_page", "view_image", "list_files", "read_file",
       "write_file", "delete_file", "run_command", "send_email", "save_permission", "revoke_permission"]
PY = f'"{sys.executable}"'


def _box(tmp_path, memory=True, **kw) -> Toolbox:
    mem = MemoryStore(tmp_path / "memory.json") if memory else None
    return Toolbox(ALL, mem, None, folder=tmp_path / "files", **kw)


def run(box: Toolbox, name: str, turn: int, said: str, **args) -> str:
    box.begin_turn(said, turn)
    return asyncio.run(box.run(name, json.dumps(args)))


# ---------------------------------------------------------------- pieces
def test_said_yes():
    for yes in ["Yes.", "yeah go ahead", "Sure, do it", "okay", "no problem, go for it", "Yep please do"]:
        assert said_yes(yes), yes
    for no in ["No.", "wait", "don't do that", "hold on a second", "what does it do?", "not yet", "yes, no wait"]:
        assert not said_yes(no), no


def test_protected_commands_are_refused_whatever_the_permissions(tmp_path):
    for cmd in ["pkill -f python", "kill -9 $PPID", "reboot", "bash /workspace/livepersona/pod/stop.sh",
                "rm -rf /workspace/livepersona", "echo x > /workspace/avtr-1/pixi.toml", "rm -rf /",
                "cat /workspace/livepersona.env", f"kill {os.getpid()}"]:
        assert protected_reason(cmd), cmd
    for cmd in ["ls -la", "df -h", "python3 -c 'print(2+2)'", "rm -rf /workspace/livepersona-files/old",
                "ls /workspace/livepersona", "pip install requests", "kill 99999999"]:
        assert protected_reason(cmd) is None, cmd
    box = _box(tmp_path)
    asyncio.run(box._save_permission({"category": "run_commands"}))  # even with a standing permission
    assert run(box, "run_command", 0, "", command="pkill -f python").startswith("Error: refused")


def test_html_to_text():
    title, text = html_to_text("<html><head><title>My Page</title><style>p{}</style></head><body><nav>Menu</nav>"
                               "<h1>Hello</h1><p>First &amp; second.</p><script>evil()</script><p>Third</p></body>")
    assert title == "My Page" and text == "Hello\nFirst & second.\nThird"


# ---------------------------------------------------------------- her folder
def test_folder_files_and_the_permission_gate(tmp_path):
    box = _box(tmp_path)
    assert run(box, "list_files", 0, "") == "(empty folder)"
    assert "only paths inside your folder" in run(box, "read_file", 0, "", path="../memory.json")
    assert "only paths inside your folder" in run(box, "write_file", 0, "", path=str(tmp_path / "x.txt"), content="x")

    # Creating a new file needs no permission
    assert run(box, "write_file", 0, "make a list", path="lists/shopping.txt", content="milk\n") == \
        "Created lists/shopping.txt (5 characters)."
    assert run(box, "read_file", 0, "", path="lists/shopping.txt") == "milk\n"
    assert run(box, "list_files", 0, "") == "lists/"

    # Changing it does: asked in turn 1, "yes" in turn 2 with the same call -> done
    ask = run(box, "write_file", 1, "add eggs", path="lists/shopping.txt", content="eggs\n", append=True)
    assert ask.startswith("NEEDS PERMISSION") and (tmp_path / "files/lists/shopping.txt").read_text() == "milk\n"
    assert run(box, "write_file", 2, "Yes go ahead", path="lists/shopping.txt", content="eggs\n", append=True) \
        .startswith("Added to")
    assert (tmp_path / "files/lists/shopping.txt").read_text() == "milk\neggs\n"

    # No approval: they said no / a different call / not the very next turn / she didn't ask first
    run(box, "delete_file", 3, "delete the list", path="lists")
    assert run(box, "delete_file", 4, "no, keep it", path="lists").startswith("NEEDS PERMISSION")
    assert run(box, "delete_file", 5, "yes", path="lists/shopping.txt").startswith("NEEDS PERMISSION")
    assert run(box, "delete_file", 7, "yes", path="lists/shopping.txt").startswith("NEEDS PERMISSION")
    assert (tmp_path / "files/lists/shopping.txt").exists()
    assert run(box, "delete_file", 8, "yes", path="lists/shopping.txt") == "Deleted lists/shopping.txt."
    assert "can't delete your whole folder" in run(box, "delete_file", 9, "yes", path=".")


def test_commands_ask_then_run_without_secrets_or_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("LP_TEST_SECRET_TOKEN", "hunter2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    box = _box(tmp_path)
    cmd = f'{PY} -c "import os; print(os.getcwd()); print(os.environ.get(\'LP_TEST_SECRET_TOKEN\', \'no-secret\')); print(repr(os.environ.get(\'CUDA_VISIBLE_DEVICES\')))"'
    assert run(box, "run_command", 0, "what folder are you in", command=cmd).startswith("NEEDS PERMISSION")
    out = run(box, "run_command", 1, "sure", command=cmd)
    assert out.startswith("exit code 0") and str(tmp_path / "files") in out
    assert "no-secret" in out and "hunter2" not in out and "''" in out  # no tokens/keys, GPU hidden

    slow = f'{PY} -c "import time; time.sleep(5)"'
    run(box, "run_command", 2, "", command=slow, timeout=1)
    assert "timed out" in run(box, "run_command", 3, "ok", command=slow, timeout=1)


def test_standing_permissions_are_confirmed_remembered_and_revocable(tmp_path):
    box = _box(tmp_path)
    echo = f"{PY} -c \"print('hi')\""
    # "You can always run commands" -> she must confirm it before it is saved
    assert run(box, "save_permission", 0, "you can always run commands", category="run_commands") \
        .startswith("NEEDS CONFIRMATION")
    assert box.permissions() == []
    assert run(box, "save_permission", 1, "yes", category="run_commands").startswith("Saved")
    assert run(box, "run_command", 2, "say hi", command=echo).startswith("exit code 0")  # no asking now

    # Remembered in the memory file, so a new call (new toolbox) still has it, and it's in her prompt
    data = json.loads((tmp_path / "memory.json").read_text("utf-8"))
    assert [p["category"] for p in data["permissions"]] == ["run_commands"]
    box2 = _box(tmp_path)
    assert "Standing permissions they gave you" in box2.prompt() and "run shell commands" in box2.prompt()
    assert run(box2, "run_command", 0, "", command=echo).startswith("exit code 0")

    # Revoking needs no confirmation
    assert run(box2, "revoke_permission", 1, "stop running commands without asking", category="run_commands") \
        .startswith("Done")
    assert run(box2, "run_command", 2, "", command=echo).startswith("NEEDS PERMISSION")

    # A prefix-limited permission covers only plain commands starting with it
    run(box2, "save_permission", 3, "", category="run_commands", command_prefix=PY)
    run(box2, "save_permission", 4, "yes please", category="run_commands", command_prefix=PY)
    assert run(box2, "run_command", 5, "", command=echo).startswith("exit code 0")
    assert run(box2, "run_command", 6, "", command=echo + " && echo more").startswith("NEEDS PERMISSION")


def test_without_a_folder_there_are_no_folder_tools(tmp_path):
    box = Toolbox(ALL, MemoryStore(tmp_path / "m.json"), None)
    assert set(box.enabled) == {"remember", "recall", "forget", "get_time", "web_search", "fetch_page", "view_image"}
    assert "own folder" not in box.prompt()


# ---------------------------------------------------------------- web pages
class _Site(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/old":
            self.send_response(302)
            self.send_header("Location", "/page")
            self.end_headers()
            return
        body = ("<html><head><title>Test Page</title></head><body><p>" + "word " * 3000 + "</p></body></html>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_fetch_page(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        # Local addresses are blocked by default (she must not poke at the pod's own services)...
        assert "private or local network" in run(_box(tmp_path), "fetch_page", 0, "", url=url + "/page")
        # ...allowed here so the test can serve a page
        box = _box(tmp_path, allow_private_fetch=True)
        out = run(box, "fetch_page", 0, "", url=url + "/old")
        assert out.startswith(f"Test Page\n{url}/page\n\nword word") and "more characters: call fetch_page with start=" in out
        start = int(out.rsplit("start=", 1)[1].rstrip("]"))
        assert run(box, "fetch_page", 0, "", url=url + "/page", start=start).startswith("Test Page")
        assert "only http" in run(box, "fetch_page", 0, "", url="file:///etc/passwd")
    finally:
        server.shutdown()


# ---------------------------------------------------------------- in a real call
@pytest.fixture()
def fake():
    f = FakeOpenAI()
    f.start()
    yield f
    f.stop()


def test_she_asks_out_loud_then_runs_it_when_you_say_yes(fake, tmp_path):
    cmd = f"{PY} -c \"print(6*7)\""
    call = {"tool_calls": [{"name": "run_command", "arguments": {"command": cmd}}]}
    fake.script = [call, {"content": "Can I run a quick Python calculation for that?"},
                   call, {"content": "It's forty two."}]

    async def main():
        s = Settings(token="t", brain="pipeline", llm_base_url=fake.base, stt_base_url=fake.base,
                     tts_base_url=fake.base, memory_file=str(tmp_path / "memory.json"), agent_dir=str(tmp_path / "files"))
        brain = PipelineBrain(s, Persona(name="Xev", system_prompt="You are Xev.", pipeline={
            "turn_silence_ms": 400, "greeting": False, "max_extra_turns": 0, "idle_after_s": 0}))
        await brain.start()
        fake.transcript = "what is six times seven"
        await _say(brain)
        asked = await _events_until_listen(brain)
        fake.transcript = "yes go ahead"
        await _say(brain)
        answered = await _events_until_listen(brain)
        await brain.close()
        return brain, asked, answered

    brain, asked, answered = asyncio.run(main())
    text = lambda evs: "".join(e.text for e in evs if e.kind == "text")  # noqa: E731
    assert text(asked) == "Can I run a quick Python calculation for that?"
    assert text(answered) == "It's forty two."
    assert fake.chat_requests[1]["messages"][-1]["content"].startswith("NEEDS PERMISSION")
    assert fake.chat_requests[3]["messages"][-1]["content"] == "exit code 0\n42"
    # Her second turn saw the first one's tool step in the conversation (so she could repeat it exactly)
    roles = [m["role"] for m in fake.chat_requests[2]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert "own folder" in fake.chat_requests[0]["messages"][0]["content"]


# ---------------------------------------------------------------- email
class _FakeSMTP:
    sent: list = []
    log: list = []

    def __init__(self, host, port, timeout=None, context=None):
        _FakeSMTP.log.append(("connect", host, port))

    def starttls(self, context=None):
        _FakeSMTP.log.append(("starttls",))

    def login(self, user, password):
        _FakeSMTP.log.append(("login", user, password))

    def send_message(self, msg):
        _FakeSMTP.sent.append(msg)

    def quit(self):
        _FakeSMTP.log.append(("quit",))


def test_send_email_asks_and_only_goes_to_allowed_addresses(tmp_path, monkeypatch):
    from conductor.brain import tools
    from conductor.brain.tools import EmailConfig

    monkeypatch.setattr(tools.smtplib, "SMTP", _FakeSMTP)
    _FakeSMTP.sent, _FakeSMTP.log = [], []
    cfg = EmailConfig("mail.example.com", 587, "her@example.com", "s3cret", "", ("me@example.com", "other@example.com"))
    box = _box(tmp_path, email=cfg)
    assert "send_email" in box.enabled and "only to: me@example.com, other@example.com" in box.prompt()

    (tmp_path / "files").mkdir(exist_ok=True)
    (tmp_path / "files" / "list.txt").write_text("milk\n")
    args = {"subject": "Your list", "body": "Here it is.", "attachments": ["list.txt"]}
    assert "only email me@example.com" in run(box, "send_email", 0, "", to="stranger@example.org", **args)
    asked = run(box, "send_email", 1, "email me the list", **args)
    assert asked.startswith("NEEDS PERMISSION to send emails (to me@example.com") and not _FakeSMTP.sent
    assert run(box, "send_email", 2, "yes send it", **args) == "Sent to me@example.com."

    (msg,) = _FakeSMTP.sent
    assert msg["From"] == "her@example.com" and msg["To"] == "me@example.com" and msg["Subject"] == "Your list"
    assert [p.get_filename() for p in msg.iter_attachments()] == ["list.txt"]
    assert _FakeSMTP.log[:3] == [("connect", "mail.example.com", 587), ("starttls",), ("login", "her@example.com", "s3cret")]

    # No email settings -> no email tool
    assert "send_email" not in _box(tmp_path).enabled


# ---------------------------------------------------------------- view_image
def _png(path, w=2000, h=1000):
    import cv2
    import numpy as np

    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (0, 0, 255)  # left half red (BGR)
    cv2.imwrite(str(path), img)


def test_view_image_loads_scales_and_hands_over(tmp_path):
    import base64

    import cv2
    import numpy as np

    box = _box(tmp_path)
    (tmp_path / "files" / "photos").mkdir(parents=True, exist_ok=True)
    _png(tmp_path / "files" / "photos" / "big.png")
    (tmp_path / "files" / "notes.txt").write_text("not an image")

    assert run(box, "view_image", 0, "", path="photos/big.png") == "Here it is: photos/big.png (the image follows)."
    ((label, url),) = box.take_images()
    assert label == "photos/big.png" and url.startswith("data:image/jpeg;base64,") and box.take_images() == []
    img = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (640, 1280)  # scaled to 1280 on the long side
    assert "isn't an image" in run(box, "view_image", 0, "", path="notes.txt")
    assert "either a path" in run(box, "view_image", 0, "")
    assert "only paths inside your folder" in run(box, "view_image", 0, "", path="../memory.json")
    assert "view_image" not in Toolbox(ALL + ["view_image"], None, None, vision=False).enabled


def test_she_sees_an_image_from_her_folder(fake, tmp_path):
    (tmp_path / "files").mkdir()
    _png(tmp_path / "files" / "cat.png", 400, 300)
    fake.script = [{"tool_calls": [{"name": "view_image", "arguments": {"path": "cat.png"}}]},
                   {"content": "That's a half red picture."}]

    async def main():
        s = Settings(token="t", brain="pipeline", llm_base_url=fake.base, stt_base_url=fake.base,
                     tts_base_url=fake.base, agent_dir=str(tmp_path / "files"))
        brain = PipelineBrain(s, Persona(system_prompt="You are Xev.", pipeline={
            "turn_silence_ms": 400, "memory": False, "greeting": False, "max_extra_turns": 0, "idle_after_s": 0}))
        await brain.start()
        await _say(brain)
        events = await _events_until_listen(brain)
        await brain.close()
        return brain, events

    brain, events = asyncio.run(main())
    assert "".join(e.text for e in events if e.kind == "text") == "That's a half red picture."
    tool_msg, image_msg = fake.chat_requests[1]["messages"][-2:]
    assert tool_msg["role"] == "tool" and "the image follows" in tool_msg["content"]
    assert image_msg["role"] == "user" and image_msg["content"][0]["text"].endswith("cat.png")
    assert image_msg["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # Afterwards the conversation keeps only a note, not the picture
    assert [m["role"] for m in brain.history] == ["user", "assistant", "tool", "user", "assistant"]
    assert brain.history[3]["content"].endswith("(no longer attached)")
