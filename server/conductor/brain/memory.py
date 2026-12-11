"""Her long-term memory for the pipeline brain: one JSON file, readable and easy to save or delete.

    {"version": 1,
     "memories":    [{"id": 3, "text": "Their dog is called Biscuit.", "saved": "2026-12-04T15:02:11"}],
     "calls":       [{"date": "2026-12-04T14:40:00", "summary": "We talked about ..."}],
     "permissions": [{"category": "run_commands", "prefix": "", "granted": "2026-12-10T20:01:00"}]}

On the pod it lives at /workspace/livepersona-memory.json (LIVEPERSONA_MEMORY_FILE). Delete the file to
start over; copy it somewhere to keep her memories. Without a file (local development) memories last only
until the Conductor restarts.

Every change re-reads the file and replaces it atomically, so nothing is half-written and an end-of-call
summary finishing while the next call runs can't overwrite that call's new memories.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

_RAM: dict | None = None  # memory without a file: shared by the calls of one Conductor process

_STOP = set("""a an and are as at be been but by can could did do does for from had has have he her hers him his
how i if in into is it its just me my of on or our she so than that the their theirs them they this to too
us was we were what when where which who why will with would you your yours about like really very""".split())


def _words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        w = w.strip("'")
        if w.endswith("'s"):
            w = w[:-2]
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # crude plural/verb stemming: dogs -> dog, likes -> like
        if w and w not in _STOP and (len(w) > 2 or w.isdigit()):
            out.add(w)
    return out


def _empty() -> dict:
    return {"version": 1, "memories": [], "calls": []}


class MemoryStore:
    def __init__(self, path: str | os.PathLike | None) -> None:
        self.path = Path(path) if path else None

    # ------------------------------------------------------------------ file
    def load(self) -> dict:
        global _RAM
        if self.path is None:
            if _RAM is None:
                _RAM = _empty()
            return json.loads(json.dumps(_RAM))
        if not self.path.is_file():
            return _empty()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
        except Exception as exc:  # noqa: BLE001
            bad = self.path.with_name(f"{self.path.name}.unreadable-{int(time.time())}")
            os.replace(self.path, bad)
            log.warning("memory file was unreadable (%s); moved it to %s and started a new one", exc, bad)
            return _empty()
        data.setdefault("version", 1)
        data["memories"] = [m for m in data.get("memories") or [] if isinstance(m, dict) and m.get("text")]
        data["calls"] = [c for c in data.get("calls") or [] if isinstance(c, dict) and c.get("summary")]
        return data

    def save(self, data: dict) -> None:
        global _RAM
        if self.path is None:
            _RAM = json.loads(json.dumps(data))
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ operations
    def remember(self, text: str) -> str:
        text = " ".join(str(text).split())[:500]
        if not text:
            return "Nothing to remember."
        data = self.load()
        if any(m["text"].lower() == text.lower() for m in data["memories"]):
            return "Already remembered."
        next_id = max((int(m.get("id", 0)) for m in data["memories"]), default=0) + 1
        data["memories"].append({"id": next_id, "text": text, "saved": _now()})
        self.save(data)
        return "Remembered."

    def recall(self, query: str, limit: int = 6) -> list[str]:
        q = _words(query)
        data = self.load()
        scored: list[tuple[float, str]] = []
        for m in data["memories"]:
            hit = len(q & _words(m["text"]))
            if hit:
                scored.append((hit + 0.001 * int(m.get("id", 0)), f"({m.get('saved', '')[:10]}) {m['text']}"))
        for c in data["calls"]:
            hit = len(q & _words(c["summary"]))
            if hit:
                scored.append((hit - 0.5, f"(call on {c.get('date', '')[:10]}) {c['summary']}"))
        scored.sort(key=lambda s: -s[0])
        return [text for _score, text in scored[:limit]]

    def forget(self, what: str) -> list[str]:
        """Removes the memories that best match `what` (most of its words); returns their texts."""
        q = _words(what)
        if not q:
            return []
        data = self.load()
        scored = [(len(q & _words(m["text"])) / len(q), m) for m in data["memories"]]
        best = max((s for s, _m in scored), default=0.0)
        if best < 0.5:
            return []
        gone = [m for s, m in scored if s >= max(0.5, best - 0.01)][:3]
        data["memories"] = [m for m in data["memories"] if m not in gone]
        self.save(data)
        return [m["text"] for m in gone]

    def add_call(self, summary: str, started: str | None = None) -> None:
        summary = " ".join(str(summary).split())[:1500]
        if not summary:
            return
        data = self.load()
        data["calls"].append({"date": started or _now(), "summary": summary})
        data["calls"] = data["calls"][-50:]
        self.save(data)

    def prompt_section(self, max_chars: int = 6000, calls: int = 5) -> str:
        """What goes into her system prompt at the start of a call (newest memories win if it's long)."""
        data = self.load()
        mem_lines: list[str] = []
        used = 0
        for m in reversed(data["memories"]):
            line = f"- {m['text']}"
            if used + len(line) > max_chars:
                break
            mem_lines.insert(0, line)
            used += len(line) + 1
        call_lines = [f"- {c.get('date', '')[:10]}: {c['summary']}" for c in data["calls"][-calls:]]
        parts = []
        if mem_lines:
            older = len(data["memories"]) - len(mem_lines)
            more = f" ({older} older ones: use recall)" if older else ""
            parts.append("Your notes from earlier calls, about them and about who you are to them" + more + ":\n"
                         + "\n".join(mem_lines))
        if call_lines:
            parts.append("Your last calls with them:\n" + "\n".join(call_lines))
        if not parts:
            return "This is your first call with them: you have no notes about them yet."
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ standing permissions
    def permissions(self) -> list[dict]:
        return [p for p in self.load().get("permissions") or [] if isinstance(p, dict) and p.get("category")]

    def add_permission(self, category: str, prefix: str = "") -> None:
        data = self.load()
        perms = [p for p in data.get("permissions") or []
                 if not (p.get("category") == category and (p.get("prefix") or "") == prefix)]
        perms.append({"category": category, "prefix": prefix, "granted": _now()})
        data["permissions"] = perms
        self.save(data)

    def remove_permission(self, category: str) -> int:
        data = self.load()
        before = data.get("permissions") or []
        data["permissions"] = [p for p in before if p.get("category") != category]
        self.save(data)
        return len(before) - len(data["permissions"])

    def counts(self) -> tuple[int, int]:
        data = self.load()
        return len(data["memories"]), len(data["calls"])


def _now() -> str:
    return datetime.now().astimezone().replace(microsecond=0).isoformat()
