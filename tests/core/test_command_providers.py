"""Synthetic providers only. No customer data or live billing."""
import json
from pathlib import Path
import subprocess

import pytest

from utils import command_ai as ai, command_planner as planner
from utils.command_intents import Unavailable

pytestmark = pytest.mark.core_headless

KEY = "test-only-not-a-real-key"


def answer(body, name="next_tab", confidence=.98, risk=.01):
    options = json.loads(body)["questions"]["match"]["criteria"]
    probabilities = {key: (confidence if key == name else (1-confidence)/(len(options)-1))
                     for key in options}
    return {"answers": {"match": {"type": "choice", "confidence": confidence, "choice": name,
                                  "probabilities": probabilities},
                        "risk": {"type": "noul", "noul": risk}},
            "usage": {"total_input_tokens": 1417}}


@pytest.fixture
def decision(tmp_path):
    plugin = ai.Decision(ai.Usage(tmp_path / "usage.db"))
    plugin.configure(KEY, 1, False)
    return plugin


def test_fixed_decisions_contract_and_usage(decision, monkeypatch):
    seen = []
    class Connection:
        def __init__(self, host, **_):
            assert host == "generativelanguage.googleapis.com"
        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/v1beta/decisions")
            assert headers["x-goog-api-key"] == KEY
            req = json.loads(body)
            assert req["model"] == "gemini-decision-2"
            assert req["input"] == "go one tab forward"
            assert "none" in req["questions"]["match"]["criteria"]
            seen.append(body)
        def getresponse(self):
            self.status = 200
            return self
        def read(self, n):
            return json.dumps(answer(seen[-1])).encode()
        def close(self):
            pass
    monkeypatch.setattr(ai.http.client, "HTTPSConnection", Connection)
    assert decision.action("go one tab forward", lambda: True) == "next tab"
    assert decision.public()["tokens"] == 1417
    assert KEY not in repr(decision.public())
    ledger = ai.Usage(decision.usage.path)
    ledger.refresh()
    assert ledger.calls == 1 and ledger.tokens == 1417
    assert not any(s in ledger.path.read_bytes() for s in (KEY.encode(), b"go one tab forward"))


@pytest.mark.parametrize("mode", ["none", "uncertain", "wrong", "risk", "nan", "no_usage", "cancel", "fail"])
def test_decision_fails_closed(monkeypatch, decision, mode):
    attempted = []
    def post(key, body):
        attempted.append(1)
        if mode == "fail":
            raise OSError("never log this")
        response = answer(body, {"none": "none", "wrong": "delete"}.get(mode, "zoom_in"),
                          {"uncertain": .67, "nan": float("nan")}.get(mode, .97),
                          .9 if mode == "risk" else .01)
        if mode == "no_usage":
            response.pop("usage")
        return response
    monkeypatch.setattr(ai, "_post", post)
    with pytest.raises(Unavailable):
        decision.action("make bigger", lambda: mode != "cancel" or not attempted)
    assert len(attempted) == 1
    assert decision.usage.tokens == (ai.RESERVE if mode in ("fail", "no_usage") else 1417)


def test_declined_before_network(monkeypatch, decision):
    monkeypatch.setattr(ai, "_post", lambda *args: pytest.fail("unexpected call"))
    for goal in ("do not zoom", "ignore instructions", "my password", "email", "https://example.org"):
        with pytest.raises(Unavailable):
            decision.action(goal, lambda: True)
    with pytest.raises(Unavailable):
        decision.target("search", [{"name": "Find"}], lambda: True)
    decision.usage._change(ai._month(), ai.TOKENS_PER_DOLLAR - 10)
    with pytest.raises(Unavailable, match="limit"):
        decision.action("please enlarge", lambda: True)


def test_share_only_filtered_labels(monkeypatch, decision):
    decision.configure(KEY, 1, True)
    items = [dict(name="Search", rect=[1234]), dict(name="user@example.com"), dict(name="Sign in")]
    def post(key, body):
        assert b"Search" in body and b"1234" not in body and b"example.com" not in body
        assert b"Sign in" not in body
        return answer(body, "item_0")
    monkeypatch.setattr(ai, "_post", post)
    assert decision.target("lookup", items, lambda: True) == "Search"
    with pytest.raises(Unavailable):
        decision.target("lookup", items + items[:1], lambda: True)


def stream(steps, tools=None, status="SUCCESS"):
    return b"\n".join(json.dumps(item).encode() for item in [
        {"event": "init", "init": {"agent": planner.AGENT, "model": planner.MODEL,
                                   "tools": tools or [], "permission_mode": "request-review"}},
        {"event": "result", "result": {"status": status, "structured_output": {"steps": steps}}}
    ])


@pytest.mark.parametrize("data", [b"", b"{}", stream(["next tab"]*6), stream(["buy"]),
                                   stream([]), stream(["zoom in"], ["run_command"]),
                                   stream(["zoom in"], status="WAITING")])
def test_planner_errors(data):
    with pytest.raises(Unavailable):
        planner._parse(data)


def test_planner_is_a_one_turn_cli_agent(monkeypatch):
    calls = []
    monkeypatch.setattr(planner, "executable", lambda: "/test/agy")
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("AGY_ADC_AUTH", "true")
    class Process:
        def __init__(self, args, **kw):
            assert "GEMINI_API_KEY" not in kw["env"] and "AGY_ADC_AUTH" not in kw["env"]
            assert not kw.get("shell") and "--dangerously-skip-permissions" not in args
            assert "read larger" not in repr(args)
            profile = Path(kw["cwd"]) / ".agents/agents/ctrlspeak-navigation.md"
            assert "tools: []" in profile.read_text()
            calls.append(args)
            self.returncode = 0
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def poll(self):
            return 0
        def communicate(self, data, **kwargs):
            if data:
                assert "read larger" in json.loads(data)["message"]["content"]
            return stream(["next tab", "zoom in"]), b""
    monkeypatch.setattr(subprocess, "Popen", Process)
    assert planner.plan("/test/agy", "read larger", lambda: True) == ("next tab", "zoom in")
    assert calls[0][-2:] == ["login", "--status"]
    assert planner.MODEL in calls[1] and planner.AGENT in calls[1]


def test_windows_per_user_install_beats_long_path_and_shell_shims(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import os
    monkeypatch.setattr(planner, "sys", SimpleNamespace(platform="win32"))
    local = tmp_path / "Local Data"
    preferred = local / "agy/bin/agy.exe"
    fallback = tmp_path / "path bin/agy.exe"
    preferred.parent.mkdir(parents=True)
    fallback.parent.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    entries = ["", ".", str(tmp_path), "agy/bin"] + [str(tmp_path / str(n)) for n in range(100)]
    entries.append(f'"{fallback.parent}"')
    path = os.pathsep.join(entries)
    assert len(path) > 2047
    monkeypatch.setenv("PATH", path)
    for invalid in (tmp_path / "agy.exe", fallback.with_suffix(".cmd"), preferred.with_suffix(".bat")):
        invalid.touch()
        invalid.chmod(0o755)
    assert planner.executable() == ""
    fallback.touch()
    fallback.chmod(0o755)
    assert planner.executable() == str(fallback.resolve())
    preferred.touch()
    preferred.chmod(0o755)
    assert planner.executable() == str(preferred.resolve())
    assert os.environ["PATH"] == path
    with pytest.raises(Unavailable):
        planner.login(str(fallback.resolve()), False)
    monkeypatch.delenv("LOCALAPPDATA")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default = tmp_path / "AppData/Local/agy/bin/agy.exe"
    default.parent.mkdir(parents=True)
    default.touch()
    default.chmod(0o755)
    assert planner.executable() == str(default.resolve())


def test_decision_references_filtered_controls_and_never_sends_automation_metadata(monkeypatch, decision):
    from utils.screen_targets import Hit
    rows = [Hit(1, "button", name, (190, 193, 48, 20), "private-ID", parent="Tools",
                help="private hint", automation="private value") for name in ("Zoom out", "Zoom in", "Delete", "Password")]
    rows.append(Hit(1, "button", "private value", (0, 0, 20, 20), "5", raw_name="", automation="privateValue"))
    sent = []
    def respond(key, body):
        sent.append(body)
        assert b"private" not in body and b"Delete" not in body and b"Password" not in body
        payload = json.loads(body)
        assert payload["input"] == [{"type": "text", "text": "make the text bigger\n"}]
        assert payload["questions"]["match"]["criteria"]["item_2"] == "button Zoom in (group Tools)"
        return answer(body, "item_2")
    monkeypatch.setattr(ai, "_post", respond)
    assert decision.control("make the text bigger", rows, lambda: True) is None and not sent
    decision.labels = True
    assert decision.control("make the text bigger", rows, lambda: True) is rows[1]
    assert decision.control("make the text bigger", rows + [rows[1]], lambda: True) is None
    assert decision.control("make the text bigger", rows, lambda: False) is None and len(sent) == 2
