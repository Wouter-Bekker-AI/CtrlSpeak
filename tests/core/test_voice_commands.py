"""No microphone, user input, credentials or network services."""
from __future__ import annotations
from types import SimpleNamespace
import threading

import pytest

from utils import command_desktop as desktop, command_intents as speech, voice_commands as voice
from utils.dictation_integration import DesktopDictationController
from utils.transcription_backend import BackendConfig

pytestmark = pytest.mark.core_headless

GOOD = {
    "scroll down": "scroll down", "scroll up": "scroll up", "next tab": "next tab",
    "previous tab": "previous tab", "zoom in": "zoom in", "zoom out": "zoom out",
    "scroll down a bit": "scroll down", "scroll up a little": "scroll up",
    "switch to the next tab": "next tab", "go to the previous tab": "previous tab",
}
BAD = ["do not scroll down", "don't zoom in", "next tab and close", "never zoom out", "next tab or previous tab",
       "type next tab", "say zoom in", "this is a test", "open a new tab", "zoom in then scroll down"]


def test_50_short_utterances_and_50_near_misses():
    for prefix in ("", "Please ", "Could you ", "Would you please ", "Can you "):
        for phrase, action in GOOD.items():
            assert speech.parse(prefix + phrase + ".") == speech.Intent(action)
        for phrase in BAD:
            assert speech.parse(prefix + phrase + "?") is None
    assert speech.parse("scroll up\nnext tab") is None
    assert speech.parse("point to the Search") == speech.Intent("highlight", "search")
    assert speech.parse("highlight Search then click") is None


def test_gpu_route_passes_no_paid_key_and_keeps_raw_words(monkeypatch, tmp_path):
    cfg = BackendConfig("api", "https://offline.invalid", None, "disabled",
                        provider_strategy="ubuntu-gpu-only", gpu_cleanup_enabled=True)
    monkeypatch.setattr(speech, "get_session_openai_api_key", lambda: "test-key")
    seen = []
    class Client:
        def __init__(self, scoped, **kw):
            seen.append(scoped)
            assert kw["openai_api_key"] == ""
        def transcribe(self, path):
            return SimpleNamespace(raw_text="do not scroll down", text="scroll down",
                                   metadata={"provider_used": "ubuntu-gpu-large-v3-turbo"})
    monkeypatch.setattr(speech, "get_runtime_backend_config", lambda: cfg)
    monkeypatch.setattr(speech, "ApiTranscriptionClient", Client)
    words, provider = speech.recognize(tmp_path / "mock.wav", threading.Event(), None)
    assert not speech.parse(words) and provider == "Ubuntu GPU"
    assert len(seen) == 1 and not seen[0].gpu_cleanup_enabled
    assert seen[0].provider_strategy == "ubuntu-gpu-only"
    assert cfg.gpu_cleanup_enabled and cfg.provider_strategy == "ubuntu-gpu-only"


@pytest.fixture
def rig(monkeypatch, tmp_path):
    from utils import credential_store
    monkeypatch.setattr(credential_store, "load_openai_api_key", lambda: None)
    monkeypatch.setattr("utils.transcription_backend.get_session_openai_api_key", lambda: None)
    target = desktop.Target(101, 50, 107, "Chrome")
    sim = SimpleNamespace(target=target, calls=[], now=100., text="next tab", frames=0)
    def record(path, stop):
        assert stop.wait(3)
        path.write_bytes(b"synthetic"*40)
    def inspect(window, intent):
        sim.frames += 1
        return [12, 40, 88, 32] if intent.label else "selected-tab"
    def execute(window, intent, evidence, valid):
        assert valid() and evidence == "selected-tab" and window == target
        sim.calls.append(intent.action)
        return "Verified"
    host = SimpleNamespace(settings={}, client_enabled=True, record_audio=record,
                           create_recording_file_path=lambda: tmp_path/"test.wav",
                           cleanup_recording_file=lambda p: p.unlink(missing_ok=True),
                           _set_pyaudio_capture_pending=lambda v: None,
                           _transcription_state_lock=threading.RLock(), is_transcription_busy=lambda: False)
    adapter = SimpleNamespace(foreground=lambda: sim.target, inspect=inspect, execute=execute)
    host.commands = sim.cmd = voice.Commands(host, adapter, clock=lambda: sim.now)
    sim.owner = DesktopDictationController(host)
    sim.owner.mouse_ready = True
    sim.owner.mouse = SimpleNamespace(is_alive=lambda: True)
    monkeypatch.setattr(voice, "recognize", lambda *args: (sim.text, "Local Whisper"))
    def speak():
        assert sim.owner.command_edge("f8", True)
        assert sim.owner.command_edge("f8", True)  # autorepeat
        sim.now += .5
        assert sim.owner.command_edge("f8", False)
        sim.cmd.worker.join(3)
        assert not sim.cmd.worker.is_alive()
        assert not (tmp_path/"test.wav").exists()
    sim.speak = speak
    return sim


def test_default_and_preview_do_not_inspect_labels_or_send_input(rig):
    c = rig.cmd
    assert not rig.owner.command_edge("f8", True)
    c.configure(True, False, False, "f8")
    rig.speak()
    assert c.snapshot()["title"] == "Next tab"
    assert not c.approve(c.serial)
    assert rig.frames == 0 and rig.calls == []
    assert c.history[0]["action"] == "Next tab"
    c.configure(False, True, True, "f9")
    assert not (c.read or c.actions or c.history)
    c.host.settings["dictation_primary_key"] = "f8"
    with pytest.raises(ValueError):
        c.configure(True, True, True, "f8")


def test_single_use_explicit_approval(rig):
    c = rig.cmd
    c.configure(True, True, False, "f8")
    rig.speak()
    assert c.phase == "review" and not rig.calls
    assert not c.approve(c.serial-1)
    c.panel = (0, 0, 300, 150)
    c.mouse(40, 40, True)
    assert c.approve(c.serial)
    c.worker.join(2)
    assert not c.approve(c.serial)
    assert rig.calls == ["next tab"]


@pytest.mark.parametrize("change", ["expired", "focus", "takeover", "wheel", "cancel", "off", "disconnect", "wake"])
def test_interruptions_retire_unspent_approval(rig, change):
    c = rig.cmd
    c.configure(True, True, True, "f8")
    rig.speak()
    if change == "expired":
        rig.now += 16
    if change == "focus":
        rig.target = desktop.Target(102, 50, 107, "Chrome")
    if change == "takeover":
        c.mouse(40, 40, True)
    if change == "wheel":
        rig.owner._scroll()
    if change == "cancel":
        c.cancel()
    if change == "off":
        c.configure(False, False, False, "f8")
    if change == "disconnect":
        c.poll(False)
    if change == "wake":
        c.host._feedback_modifiers = set()
        c.host._feedback_coordinator = None
        c.host.recording = False
        rig.owner._reset_input_after_gap()
    assert not c.approve(c.serial)
    assert rig.calls == []


def test_expired_audio_never_becomes_a_new_proposal(rig, monkeypatch):
    c = rig.cmd
    c.configure(True, True, True, "f8")
    entered = threading.Event()
    done = threading.Event()
    def wait(*a):
        entered.set()
        done.wait(3)
        return "next tab", "Ubuntu GPU"
    monkeypatch.setattr(voice, "recognize", wait)
    c.start()
    rig.now += 1
    c.release()
    assert entered.wait(2)
    c.cancel()
    assert not c.start()
    done.set()
    c.worker.join(3)
    assert not c.busy() and not c.approve(c.serial) and not rig.calls


def test_read_only_highlight(rig):
    c = rig.cmd
    rig.text = "highlight Search"
    c.configure(True, True, False, "f8")
    rig.speak()
    assert not c.rect and not rig.frames
    c.configure(True, True, True, "f8")
    rig.speak()
    assert c.rect and not c.approve(c.serial)
    assert "search" not in repr(c.history).lower()
    rig.target = None
    c.poll()
    assert not c.rect and not rig.calls


def test_highlight_requires_a_unique_exact_match():
    item = dict(name="Settings", rect=[-90, 20, 30, 40])
    assert desktop.match_label(" settings ", [item]) == item["rect"]
    for items in ([], [item, item], [dict(item, name="Reset settings")]):
        with pytest.raises(speech.Unavailable):
            desktop.match_label("settings", items)


def test_dispatch_rechecks_selected_tab_and_verifies_effect(monkeypatch):
    target = desktop.Target(1, 2, 3, "Edge")
    monkeypatch.setattr(desktop, "foreground", lambda: target)
    monkeypatch.setattr(desktop, "_ordinary_process", lambda pid: True)
    monkeypatch.setattr("utils.dictation_integration.desktop_target", lambda: 3)
    selected = ["b", "a", "b"]
    def probe(*_):
        return dict(id="test", tabs=["a","b"], selected=selected.pop(0))
    monkeypatch.setattr(desktop, "probe", probe)
    sent = []
    monkeypatch.setattr(desktop, "_send", lambda keys, valid: sent.append(keys))
    evidence = ("test", ("a","b"), "a")
    with pytest.raises(speech.Unavailable):
        desktop.execute(target, speech.Intent("next tab"), evidence, lambda: True)
    assert not sent
    message = desktop.execute(target, speech.Intent("next tab"), evidence, lambda: True)
    assert message.startswith("Verified") and sent == [(17,9)]


def test_slow_recheck_cannot_use_expired_consent(browser, monkeypatch):
    b = browser
    b.text = "next tab then zoom in"
    b.speak()
    assert b.cmd.phase == "review"
    b.cmd.desktop.execute = desktop.execute

    def slow_inspection(*_):
        b.now += voice.TIMEOUT + .1
        return b.cmd.request.evidence

    monkeypatch.setattr(desktop, "inspect", slow_inspection)
    monkeypatch.setattr(desktop, "_send", lambda *args: b.calls.append("unexpected"))
    b.approve()
    assert not b.calls and not b.cmd.busy()


def test_only_a_physical_enabled_command_key_can_be_reserved():
    from utils.hotkeys import create_global_listener
    suppressed = []
    listener = create_global_listener(
        on_press=lambda k: None, on_release=lambda k: None,
        command_edge=lambda name, down: name == "f8",
        listener_factory=lambda **kw: SimpleNamespace(**kw, suppress_event=lambda: suppressed.append(True)),
        platform_name="win32")
    hook = listener.win32_event_filter
    assert hook(256, SimpleNamespace(vkCode=0x77, flags=16)) is False
    assert hook(256, SimpleNamespace(vkCode=0x78, flags=0)) is True
    assert hook(256, SimpleNamespace(vkCode=0x77, flags=0)) is False
    assert suppressed == [True]


@pytest.fixture
def browser(rig, tmp_path):
    from utils.command_workflows import Workflows
    from utils.command_ai import Usage
    rig.selected = "a"
    rig.tabs = ("a", "b", "c")
    rig.verified = True
    rig.cmd.workflows = Workflows(tmp_path / "workflows.sqlite3")
    rig.cmd.decision.usage = Usage(tmp_path / "meter.sqlite3")
    def inspect(target, intent):
        rig.frames += 1
        return ("control", rig.tabs, rig.selected)
    def execute(target, intent, evidence, valid):
        assert valid()
        if inspect(target, intent) != evidence:
            raise speech.Unavailable("Browser changed.")
        rig.calls.append(intent.action)
        if intent.action.endswith(" tab") and rig.verified:
            delta = 1 if intent.action == "next tab" else -1
            rig.selected = rig.tabs[(rig.tabs.index(rig.selected)+delta) % len(rig.tabs)]
            return "Verified · Selected the requested tab."
        return "Shortcut sent · Effect unverified. No retry."
    rig.cmd.desktop.inspect = inspect
    rig.cmd.desktop.execute = execute
    rig.cmd.configure(True, True, True, "f8")
    def approve():
        serial = rig.cmd.serial
        assert rig.cmd.approve(serial)
        rig.cmd.worker.join(3)
        assert not rig.cmd.approve(serial)
        assert not rig.cmd.worker.is_alive()
    rig.approve = approve
    return rig


def test_run_saved_workflow_never_advances_implicitly(browser):
    b = browser
    b.cmd.workflows.save("reading mode", ["next tab", "zoom in", "scroll down"])
    b.text = "Run, reading mode."
    b.speak()
    assert b.cmd.snapshot()["steps"] == ["next tab", "zoom in", "scroll down"]
    assert not b.calls
    b.approve()
    assert b.calls == ["next tab"] and b.cmd.phase == "review"
    assert b.selected == "b"
    b.approve()
    assert b.calls == ["next tab", "zoom in"] and b.cmd.phase == "verify"
    b.approve()
    assert b.calls == ["next tab", "zoom in"] and b.cmd.phase == "review"
    b.approve()
    assert b.cmd.phase == "verify"
    b.approve()
    assert b.calls == ["next tab", "zoom in", "scroll down"] and not b.cmd.busy()
    assert "All steps checked" in b.cmd.message and "3/3" in b.cmd.message
    assert "reading mode" not in repr(b.cmd.history)


@pytest.mark.parametrize("fault", ["cancel", "timeout", "focus", "tab", "unverified", "stop", "wheel"])
def test_partial_plan_stops_without_retry(browser, fault):
    b = browser
    b.text = "next tab then zoom in"
    b.verified = fault != "unverified"
    b.speak()
    b.approve()
    if fault == "cancel":
        b.cmd.cancel()
    if fault == "timeout":
        b.now += 16
    if fault == "focus":
        b.target = None
    if fault == "stop":
        b.cmd.configure(False, False, False, "f8")
    if fault == "wheel":
        b.owner._scroll()
    if fault == "tab":
        b.selected = "c"
        b.approve()
    assert not b.cmd.approve(b.cmd.serial)
    assert b.calls == ["next tab"] and not b.cmd.busy()


def test_no_resume_after_manual_check_if_tab_moves(browser):
    b = browser
    b.text = "scroll up then zoom out"
    b.speak()
    b.approve()
    assert b.cmd.phase == "verify"
    b.selected = "c"
    b.approve()
    assert not b.cmd.busy() and b.calls == ["scroll up"]


def test_ordinary_phrases_are_never_sent_to_ai(browser, monkeypatch):
    b = browser
    b.cmd.set_decision("mock-key-long-enough", 1, True)
    monkeypatch.setattr(b.cmd.decision, "action", lambda *a, **k: pytest.fail("no delegation"))
    for phrase in ["do not scroll down", "how are you", "assist don't zoom", "assist next tab",
                   "next tab then zoom out", "plan next tab then zoom out", "run unknown"]:
        b.text = phrase
        b.speak()
        b.cmd.cancel()
    assert not b.calls and b.cmd.decision.usage.calls == 0
    assert "mock-key" not in repr(b.cmd.snapshot())
    b.cmd.configure(False, False, False, "f8")
    assert not b.cmd.decision.enabled and not b.cmd.decision.labels


def test_decision_chooses_label_but_cannot_click(browser, monkeypatch):
    b = browser
    b.cmd.set_decision("mock-key-long-enough", 1, True)
    b.cmd.desktop.visible_controls = lambda _: [dict(name="Search", rect=[1, 1, 20, 20])]
    def inspect(t, intent):
        assert intent.label == "Search"
        return [1, 1, 20, 20]
    b.cmd.desktop.inspect = inspect
    monkeypatch.setattr(b.cmd.decision, "target", lambda *a: "Search")
    b.text = "find lookup"
    b.speak()
    assert b.cmd.rect == [1, 1, 20, 20] and not b.calls
    assert not b.cmd.approve(b.cmd.serial)


def test_opt_in_planning_route(browser, monkeypatch):
    b = browser
    b.cmd.set_decision("mock-key-long-enough", 1, False)
    monkeypatch.setattr(voice.command_planner, "executable", lambda: "test-cli")
    b.cmd.set_planner("test-cli")
    stages = []
    def decide(goal, valid, allow_plan):
        assert valid() and allow_plan
        stages.append("first")
        return "plan"
    def plan(binary, goal, valid):
        assert binary == "test-cli" and valid() and goal == "the next tab with larger text"
        stages.append("second")
        return ["next tab", "zoom in"]
    monkeypatch.setattr(b.cmd.decision, "action", decide)
    monkeypatch.setattr(voice.command_planner, "plan", plan)
    b.text = "Plan, the next tab with larger text."
    b.speak()
    assert stages == ["first", "second"] and b.cmd.phase == "review" and not b.calls
    b.approve()
    assert b.calls == ["next tab"]
    b.cmd.cancel()
    assert not b.cmd.approve(b.cmd.serial)
    b.cmd.configure(False, False, False, "f8")
    assert not b.cmd.planner


def test_ai_failure_cannot_upgrade_to_another_provider(browser, monkeypatch):
    b = browser
    b.cmd.set_decision("mock-key-long-enough", 1, False)
    b.cmd.planner = "fake"
    def refuse(*args, **kwargs):
        raise speech.Unavailable("No safe match.")
    monkeypatch.setattr(b.cmd.decision, "action", refuse)
    monkeypatch.setattr(voice.command_planner, "plan", lambda *a: pytest.fail("no fallback"))
    b.text = "Plan my reading view"
    b.speak()
    assert not b.calls and not b.cmd.busy() and b.cmd.message == "No safe match."


def assistant_fixture(rig, monkeypatch, hits):
    from utils import screen_vision, screen_windows
    c = rig.cmd
    c.host.RATE = 44100
    record = c.host.record_audio
    c.host.record_audio = lambda path, stop, endpoint: record(path, stop)
    c.configure(True, True, True, "f8")
    c.assistant.enabled = True
    monkeypatch.setattr(screen_windows, "locate", lambda *a: hits)
    monkeypatch.setattr(screen_vision, "locate", lambda *a: pytest.fail("Unnecessary capture"))

    def dispatch(hit, valid, arrived):
        assert valid()
        arrived(hit.center)
        c.mouse(*hit.center, True)
        rig.calls.append(hit.center)
        return "Verified"

    monkeypatch.setattr(screen_windows, "dispatch", dispatch)
    return c


def test_named_voice_commands_dispatch_without_manual_review(rig, monkeypatch):
    from utils.screen_targets import Hit
    hit = Hit(rig.target,"tabitem","Unseen dynamic name",(100,150,50,30),"42")
    c = assistant_fixture(rig, monkeypatch, [hit])
    rig.text = "Go to Unseen dynamic name tab"
    rig.speak()
    assert c.phase == "result" and rig.calls == [(125,165)]
    assert hit.name not in repr(c.snapshot())
    c.configure(False,False,False,"f8")
    assert not c.assistant.enabled and not c.assistant.live


def test_clarification_click_is_single_use(rig, monkeypatch):
    from utils.screen_targets import Hit
    hits = [Hit(rig.target, "tabitem", f"Research {i}", (i*100,0,90,30),str(i)) for i in range(2)]
    c = assistant_fixture(rig, monkeypatch, hits)
    rig.text = "Click Research tab"
    rig.speak()
    assert c.phase == "choose" and not rig.calls
    assert not c.assistant.choose(c.serial-1,1)
    assert c.assistant.choose(c.serial,1)
    c.worker.join(1)
    assert rig.calls == [(145,15)] and not c.assistant.choose(c.serial,1)
    rig.speak()
    rig.target = None
    assert not c.assistant.choose(c.serial,0)
    assert len(rig.calls) == 1


def test_sensitive_control_and_stop(rig, monkeypatch):
    from utils.screen_targets import Hit
    c = assistant_fixture(rig, monkeypatch, [Hit(rig.target,"button","Delete",(2,4,8,8),"1")])
    rig.text = "Click delete"
    rig.speak()
    assert c.phase == "choose" and not rig.calls
    c.cancel()
    assert not c.assistant.choose(c.serial,0)
    rig.text = "stop listening"
    c.assistant.live = True
    rig.speak()
    assert not c.assistant.live and not rig.calls


@pytest.mark.parametrize("end", ["choose", "expire", "change", "cancel", "hide", "sensitive"])
def test_f8_numbers_are_bound_to_the_window_and_single_use(rig, monkeypatch, end):
    from utils import screen_windows
    from utils.screen_targets import Hit
    label = "Delete" if end == "sensitive" else "Test record"
    hit = Hit(rig.target, "button", label, (3, 4, 8, 8), "7")
    c = assistant_fixture(rig, monkeypatch, [])
    monkeypatch.setattr(screen_windows, "numbered", lambda *args: [(hit, -180, 32)])
    rig.text = "Show numbers"
    rig.speak()
    assert c.snapshot()["numbers"] == [[-180, 32]] and label not in repr(c.snapshot())
    if end == "expire":
        rig.now += 21
        c.poll()
    if end == "change":
        rig.target = desktop.Target(102, 50, 108, "Chrome")
        c.poll()
    if end == "cancel":
        c.cancel()
    if end == "hide":
        rig.text = "Hide numbers"
        rig.speak()
    rig.text = "Click number one"
    rig.speak()
    assert not c.snapshot()["numbers"]
    if end == "sensitive":
        assert not rig.calls and c.phase == "choose"
        c.cancel()
    rig.speak()
    assert rig.calls == ([hit.center] if end == "choose" else [])


def test_fuzzy_control_requires_approval_and_parent_never_falls_back(rig, monkeypatch):
    from utils.screen_targets import Hit
    c = assistant_fixture(rig, monkeypatch, [Hit(rig.target, "button", "Preferences", (3,4,8,8), "1", suggestion=True)])
    rig.text = "Click preferances"
    rig.speak()
    assert not rig.calls and c.phase == "choose" and c.title == "Closest match"
    c.cancel()
    rig.text = "Click Edit under Shipping"
    monkeypatch.setattr("utils.screen_windows.locate", lambda *a: [])
    rig.speak()
    assert not rig.calls and "in that group" in c.message


@pytest.mark.parametrize("first", ["verified", "unknown", "focus lost"])
def test_f8_two_step_requires_observation_then_scoped_rescan(rig, monkeypatch, first):
    from utils import screen_windows
    from utils.screen_targets import Hit
    c = assistant_fixture(rig, monkeypatch, [])
    def locate(target, query, valid, *, scoped=False):
        assert valid() and scoped == bool(rig.calls)
        return [Hit(target, query.role or "button", query.description, (3,4,8,8), "x")]
    def send(hit, valid, arrived):
        arrived(hit.center)
        rig.calls.append(hit.name)
        if first == "focus lost":
            rig.target = None
        return "Click sent" if first == "unknown" else "Verified · Tab selected"
    monkeypatch.setattr(screen_windows, "locate", locate)
    monkeypatch.setattr(screen_windows, "dispatch", send)
    rig.text = "Click on the Data tab then click Sort"
    rig.speak()
    assert rig.calls == (["data", "sort"] if first == "verified" else ["data"])
    assert not c.busy()


@pytest.mark.parametrize("route, key, provider, expected", [
    ("ubuntu-gpu-preferred", True, "openai-gpt-transcribe", "OpenAI"),
    ("ubuntu-gpu-preferred", True, "ubuntu-gpu-large-v3-turbo", "Ubuntu GPU"),
    ("ubuntu-gpu-preferred", False, "nova-tiny-whisper", "Gateway Tiny"),
    ("openai-preferred", True, "ubuntu-gpu-large-v3-turbo", "Ubuntu GPU"),
    ("openai-only", True, "openai-gpt-transcribe", "OpenAI"),
    ("server-default", True, "openai-gpt-transcribe", "OpenAI"),
    ("gateway-tiny-only", True, "nova-tiny-whisper", "Gateway Tiny"),
    ("ubuntu-gpu-only", True, "openai-gpt-transcribe", None),
    ("openai-only", True, "ubuntu-gpu-large-v3-turbo", None),
    ("openai-only", False, "openai-gpt-transcribe", None),
    ("ubuntu-gpu-preferred", False, "openai-gpt-transcribe", None),
    ("ubuntu-gpu-preferred", True, "unknown", None),
])
def test_f8_uses_active_speech_route_and_raw_words(rig, monkeypatch, route, key, provider, expected):
    from utils import transcription_backend as backend
    from utils.screen_targets import Hit
    cfg = BackendConfig("api", "https://offline.invalid", "gateway", "disabled",
                        provider_strategy=route, gpu_cleanup_enabled=True)
    secret = "fake-openai-credential"
    requests = []
    def transport(url, path, **kw):
        requests.append((url, kw))
        return 200, {"id": "fixture", "text": "click Delete", "raw_text": "click Calendar",
                     "provider_used": provider, "attempts": [{"status": "unavailable"}]}, {}
    monkeypatch.setattr(backend, "post_audio", transport)
    monkeypatch.setattr(speech, "get_runtime_backend_config", lambda: cfg)
    monkeypatch.setattr(speech, "get_session_openai_api_key", lambda: secret if key else None)
    monkeypatch.setattr(voice, "recognize", speech.recognize)
    hit = Hit(rig.target, "button", "Calendar", (2,4,8,8), "1")
    c = assistant_fixture(rig, monkeypatch, [hit])
    looked_up = []
    def locate(target, query, valid):
        looked_up.append(query.description)
        return [hit]
    monkeypatch.setattr("utils.screen_windows.locate", locate)
    rig.speak()
    assert secret not in repr(c.snapshot())
    assert rig.calls == ([hit.center] if expected else [])
    assert looked_up == (["calendar"] if expected else [])
    if expected:
        assert c.history[0]["route"].startswith(expected + " · ")
    if route == "openai-only" and not key:
        assert not requests and "OpenAI API key" in c.message
        return
    assert len(requests) == 1
    url, sent = requests[0]
    assert url == cfg.api_url + "/v1/transcribe"
    assert sent["fields"] == ({} if route == "server-default" else {"strategy": route})
    forwarded = key and route not in ("ubuntu-gpu-only", "gateway-tiny-only")
    assert sent["headers"].get("X-CtrlSpeak-OpenAI-Key") == (secret if forwarded else None)


def test_assistant_typed_and_mic_use_same_dispatch_and_dock_only_transcript(rig, monkeypatch):
    from utils.screen_targets import Hit
    hit = Hit(rig.target, "button", "Observatory", (10, 20, 20, 20), "button")
    c = assistant_fixture(rig, monkeypatch, [hit])
    rig.text = "Click Observatory"
    assert c.run_text(rig.text)
    c.worker.join(2)
    assert c.history[0]["route"].startswith("Typed") and c.heard == rig.text
    assert "Observatory" not in repr(c.snapshot())
    rig.speak()
    assert rig.calls == [hit.center, hit.center]
    rig.now += 6
    c.poll()
    assert not c.heard
    c.configure(False, False, False, "f8")
    assert not c.run_text(rig.text)


def test_listen_button_uses_same_controller_and_voice_endpoint(rig, monkeypatch):
    from utils.screen_targets import Hit
    hit = Hit(rig.target, "button", "Home", (10, 20, 20, 20), "button")
    c = assistant_fixture(rig, monkeypatch, [hit])
    c.host._dictation_controller = rig.owner
    rig.text = "Click Home"
    def record(path, stop, endpoint):
        assert endpoint(b"\xff\x22" * 11200) is None
        path.write_bytes(endpoint(b"\0\0" * 30000))
    c.host.record_audio = record
    c.listen()
    c.worker.join(2)
    assert c.assistant.live and rig.calls == [hit.center]
    assert c.heard == rig.text
    c.cancel()
    assert not c.assistant.live and not c.heard
    rig.owner.mouse_ready = False
    c.listen()
    assert not c.assistant.live and "unavailable" in c.message


def test_three_steps_refresh_after_each_verified_transition(rig, monkeypatch):
    from utils import screen_windows
    from utils.screen_targets import Hit
    c = assistant_fixture(rig, monkeypatch, [])
    def read(target, query, valid, *, scoped=False):
        assert valid() and scoped == bool(rig.calls)
        assert query.description == ["accounts", "daily digest", "details"][len(rig.calls)]
        return [Hit(target, query.role or "button", query.description, (2,4,8,8), str(len(rig.calls)))]
    def activate(hit, valid, arrived):
        assert valid()
        rig.calls.append(hit.name)
        arrived(hit.center)
        return "Verified · Tab selected" if len(rig.calls) == 1 else "Verified · On"
    monkeypatch.setattr(screen_windows, "elements", lambda *_: [])
    monkeypatch.setattr(screen_windows, "locate", read)
    monkeypatch.setattr(screen_windows, "dispatch", activate)
    rig.text = "Click the Accounts tab then click the Daily digest checkbox then click Details"
    rig.speak()
    assert rig.calls == ["accounts", "daily digest", "details"] and not c.busy()
    rig.text = "Click the Accounts tab then click Details then erase the folder"
    rig.speak()
    assert len(rig.calls) == 3


def test_child_focus_changes_do_not_cancel_assistant_requests(rig, monkeypatch):
    c = assistant_fixture(rig, monkeypatch, [])
    target = rig.target
    rig.target = desktop.Target(target.hwnd, target.pid, 211, target.app)
    assert c._same_window(target)
    c.assistant.enabled = False
    assert not c._same_window(target)
    c.assistant.enabled = True
    rig.target = desktop.Target(target.hwnd, 51, target.focus, target.app)
    assert not c._same_window(target)


def test_ordinary_description_can_reach_decision_without_find_or_assist(rig, monkeypatch):
    from utils import screen_windows
    from utils.screen_targets import Hit
    c = assistant_fixture(rig, monkeypatch, [])
    options = [Hit(rig.target, "button", label, (x, 10, 30, 24), str(x))
               for label, x in (("Zoom out", 12), ("Zoom in", 54))]
    c.set_decision("temporary-test-key", 1, True)
    def resolve(target, query, valid, *, scoped, decide):
        assert scoped and valid() and query.description == "make the text bigger"
        return [decide(options)]
    monkeypatch.setattr("utils.desktop_windows.find", lambda *a: [SimpleNamespace(
        target=rig.target, minimized=False, caption="Chrome")])
    monkeypatch.setattr("utils.desktop_windows.validate", lambda *a: True)
    monkeypatch.setattr(screen_windows, "locate", resolve)
    monkeypatch.setattr(c.decision, "control", lambda goal, items, valid: items[1])
    rig.text = "Make the text bigger"
    rig.speak()
    assert rig.calls == [options[1].center] and "Decision 2" in c.history[0]["route"]


def test_commands_task_provider_snapshot_persist_and_600_char_run_text(rig, monkeypatch):
    from utils import config_paths, credential_store

    c = rig.cmd
    c.configure(True, True, True, "f8")
    c.assistant.enabled = True
    # STT key alone must NEVER unlock paid Desktop Agent OpenAI without dedicated key + opt-in.
    monkeypatch.setattr(credential_store, "load_openai_api_key", lambda: "sk-stt-only-key")
    monkeypatch.setattr(credential_store, "has_agent_api_key", lambda rid: rid == "openai_paid")
    monkeypatch.setattr(credential_store, "load_agent_api_key", lambda rid: "sk-synthetic-cmd-key" if rid == "openai_paid" else None)
    monkeypatch.setattr("utils.transcription_backend.get_session_openai_api_key", lambda: None)
    assert c.openai_tasks_ready(force=True) is False  # Paid opt-in is OFF by default!

    routing = dict(c.agent_routing)
    routing["routes"]["openai_paid"]["paid_opt_in"] = True
    routing["routes"]["openai_paid"]["enabled"] = True
    c.set_agent_routing(routing)

    c.set_task_provider("openai", "gpt-6.3-astra", persist=True)
    snap = c.snapshot()
    assert snap["taskProvider"] == "openai"
    assert snap["taskModel"] == "gpt-6.3-astra"
    assert snap["taskModels"] == ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"]
    assert snap["openaiTasksReady"] is True
    assert snap["effectiveTaskProvider"] == "openai"
    assert snap["agentRouteId"] == "openai_paid"
    assert snap["step"] == 0 and snap["maxSteps"] == 30
    assert "sk-synthetic-cmd-key" not in repr(snap)
    assert config_paths.load_settings()["task_provider"] == "openai"
    assert config_paths.load_settings()["task_model"] == "gpt-6.3-astra"

    with pytest.raises(ValueError):
        c.set_task_provider("bogus")
    with pytest.raises(ValueError):
        c.set_task_provider("openai", "bogus-model")

    # run_text accepts rich task goals up to 600 chars and rejects >600 chars
    received = []
    monkeypatch.setattr(c, "propose", lambda req, text: received.append(text) or c._finish(req, "Done"))
    rich_goal = "Open Chrome, research Voyager 1 launch date, then summarize in Notepad: " + ("a" * 500)
    assert 260 < len(rich_goal) <= 600
    assert c.run_text(rich_goal) is True
    c.worker.join(2)
    assert received == [rich_goal]
    assert c.run_text("z" * 601) is False


def test_agent_tasks_stt_preserves_126_rule_gateway_cleanup_and_local_overrides(rig, monkeypatch, tmp_path):
    from utils import config_paths, local_corrections

    c = rig.cmd
    c.configure(True, True, True, "f8")
    c.assistant.enabled = True
    c.assistant.tasks = True

    cfg = BackendConfig("api", "https://offline.invalid", None, "active_field_on_enter",
                        provider_strategy="ubuntu-gpu-only", gpu_cleanup_enabled=True)
    seen = []

    class Client:
        def __init__(self, scoped, **kw):
            seen.append(scoped)

        def transcribe(self, path):
            return SimpleNamespace(
                raw_text="open control speak in pie charm",
                text="Open CtrlSpeak in PyCharm",
                metadata={"provider_used": "ubuntu-gpu-large-v3-turbo"},
            )

    monkeypatch.setattr(speech, "get_runtime_backend_config", lambda: cfg)
    monkeypatch.setattr(speech, "ApiTranscriptionClient", Client)
    words, provider = speech.recognize(tmp_path / "mock.wav", threading.Event(), rig.cmd.host)
    assert words == "Open CtrlSpeak in PyCharm" and provider == "Ubuntu GPU"
    assert seen[0].gpu_cleanup_enabled is True
    assert seen[0].feedback_capture_method == "disabled"

    # Bundled mode applies read-only exact overrides from LocalCorrectionLibrary when tasks=True
    lib = local_corrections.LocalCorrectionLibrary(config_paths.get_config_dir() / local_corrections.LOCAL_CORRECTIONS_FILENAME)
    rec = lib.record_transcription("open control speak")
    lib.approve_exact_override(rec.transcription_id, confirmed_text="Open CtrlSpeak", capture_method="manual")
    bundled_cfg = BackendConfig("bundled", "http://127.0.0.1:8765", None, "disabled")
    rig.cmd.host.settings["mode"] = "client_server"
    monkeypatch.setattr(speech, "get_runtime_backend_config", lambda: bundled_cfg)
    monkeypatch.setattr("utils.models.transcribe_local", lambda *a, **kw: "open control speak")
    local_words, local_provider = speech.recognize(tmp_path / "mock.wav", threading.Event(), rig.cmd.host)
    assert local_words == "Open CtrlSpeak" and local_provider == "Local Whisper"


def test_effective_task_provider_auto_precedence_and_native_tray_callbacks(rig, monkeypatch):
    from utils import credential_store, system

    c = rig.cmd
    monkeypatch.setattr(credential_store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr(credential_store, "load_agent_api_key", lambda rid: None)
    monkeypatch.setattr("utils.transcription_backend.get_session_openai_api_key", lambda: None)
    c.configure(True, True, True, "f8")
    c.task_provider = ""
    # Auto ("") prioritizes OpenAI Subscription (Codex) first when signed in,
    # then Antigravity Subscription (Helium), then Gemini Free (never un-opted Paid!).
    c.codex_binary = "codex.exe"
    c._codex_signed_in = True
    assert c.effective_agent_route(force=True) == "openai_sub"
    assert c.effective_task_provider(force=True) == "openai"
    monkeypatch.setattr(voice.credential_store, "gemini_free_confirmed", lambda key: key == "synthetic-gemini-key")
    c.set_decision("synthetic-gemini-key", 1, False)
    assert c.effective_task_provider(force=True) == "openai"
    c.planner = "agy"
    assert c.effective_task_provider(force=True) == "openai"
    # Explicit provider overrides still work
    c.set_task_provider("gemini")
    assert c.effective_task_provider(force=True) == "gemini"
    c.set_task_provider("helium")
    assert c.effective_task_provider(force=True) == "helium"
    # When Codex is unavailable, Auto falls back antigravity_sub (helium) -> gemini_free (gemini)
    c.set_task_provider("")
    c._codex_signed_in = False
    assert c.effective_agent_route(force=True) == "antigravity_sub"
    assert c.effective_task_provider(force=True) == "helium"
    c.planner = ""
    assert c.effective_agent_route(force=True) == "gemini_free"
    assert c.effective_task_provider(force=True) == "gemini"

    # Native tray callbacks enqueue utils.gui._open_agent_bar / _open_commands_page / _open_key_phrases_page
    queued = []
    icon, fn_bar, fn_cmd, fn_kp = object(), object(), object(), object()
    monkeypatch.setitem(
        __import__("sys").modules,
        "utils.gui",
        SimpleNamespace(_open_agent_bar=fn_bar, _open_commands_page=fn_cmd, _open_key_phrases_page=fn_kp),
    )
    monkeypatch.setattr(system, "enqueue_management_task", lambda *args: queued.append(args))
    system.open_agent_bar_from_tray(icon, None)
    system.open_commands_from_tray(icon, None)
    system.open_key_phrases_from_tray(icon, None)
    assert queued == [(fn_bar, icon), (fn_cmd, icon), (fn_kp, icon)]


def test_window_command_miss_falls_back_to_runner_and_full_desktop_survives_focus_transitions(rig, monkeypatch):
    import os
    from utils import desktop_tasks, desktop_windows

    c = rig.cmd
    c.configure(True, True, True, "f8")
    monkeypatch.setattr(voice.credential_store, "gemini_free_confirmed", lambda key: key == "synthetic-gemini-key")
    c.set_decision("synthetic-gemini-key", 1, False)
    c.assistant.enabled = True
    c.assistant.tasks = True

    runner_goals = []

    class FakeRunner:
        def __init__(self, commands, job, goal):
            self.goal = goal

        def run(self):
            runner_goals.append(self.goal)

    monkeypatch.setattr(desktop_windows, "find", lambda *a, **kw: (_ for _ in ()).throw(
        speech.Unavailable("No matching window. Try part of the title or the app name.")
    ))
    monkeypatch.setattr(desktop_tasks, "Runner", FakeRunner)

    job = voice.Request(1, rig.now, rig.target, route="Typed")
    c.request = job
    assert c.assistant.handle(job, "Please maximize the video that is playing") is True
    assert runner_goals == ["Please maximize the video that is playing"]

    # full_desktop _current() survives CtrlSpeak PID target and transient foreground() == None
    own_target = desktop.Target(777, os.getpid(), 1, "ctrlspeak")
    job_fd = voice.Request(2, rig.now, own_target, route="Typed")
    job_fd.task = SimpleNamespace(full_desktop=True)
    c.request = job_fd
    rig.target = desktop.Target(101, 50, 107, "Chrome")
    assert c._current(job_fd) is True
    job_fd.target = rig.target
    rig.target = None
    assert c._current(job_fd) is True
    # Explicit cancellation still stops immediately
    job_fd.cancelled.set()
    assert c._current(job_fd) is False


def test_annotations_lifecycle_ttl_expiry_and_cancel_clear(rig):
    c = rig.cmd
    c.configure(True, True, True, "f8")
    mark = {
        "id": "m1", "kind": "callout", "screen": 1, "rect": None,
        "start": [100, 100], "end": [150, 150], "labelRect": [60, 60, 120, 36],
        "text": "Here", "color": "aurora", "placement": "above", "arrow": True, "curved": True,
    }
    c.set_annotations([mark], ttl=45.0)
    assert len(c.snapshot()["annotations"]) == 1

    # Persists before 45s TTL
    rig.now += 20.0
    c.poll()
    assert len(c.snapshot()["annotations"]) == 1

    # Auto-expires after 45s TTL
    rig.now += 26.0
    c.poll()
    assert c.snapshot()["annotations"] == []

    # Cleared immediately on clear_annotations() and cancel()
    c.set_annotations([mark], ttl=45.0)
    c.clear_annotations()
    assert c.snapshot()["annotations"] == []

    c.set_annotations([mark], ttl=45.0)
    c.cancel()
    assert c.snapshot()["annotations"] == []


@pytest.mark.parametrize(
    ("category", "expected_fragment"),
    [
        ("empty_transcript", "No speech detected"),
        ("language_policy_violation", "Allowed output languages"),
        ("gateway_auth_failed", "bearer token"),
        ("gateway_busy", "gateway is busy"),
        ("providers_exhausted", "No configured speech provider"),
        ("connection_failed", "Could not connect"),
        ("dns_failed", "Could not resolve"),
        ("invalid_route", "not available on this gateway"),
    ],
)
def test_recognize_maps_api_error_categories_honestly(rig, monkeypatch, tmp_path, category, expected_fragment):
    from utils.transcription_backend import ApiBackendError

    cfg = BackendConfig("api", "https://offline.invalid", "tok", "disabled", provider_strategy="ubuntu-gpu-preferred")
    monkeypatch.setattr(speech, "get_runtime_backend_config", lambda: cfg)
    monkeypatch.setattr(speech, "get_session_openai_api_key", lambda: "sk-test")

    class FailingClient:
        def __init__(self, *a, **kw):
            pass

        def transcribe(self, path):
            raise ApiBackendError("synthetic failure", category=category)

    monkeypatch.setattr(speech, "ApiTranscriptionClient", FailingClient)
    with pytest.raises(speech.Unavailable) as exc_info:
        speech.recognize(tmp_path / "clip.wav", threading.Event(), rig.cmd.host)
    assert expected_fragment in str(exc_info.value)
    assert "Speech route unavailable" not in str(exc_info.value)


def test_assistant_vad_calibrates_ambient_hum_and_ignores_steady_fan(rig, monkeypatch):
    import struct
    from utils.screen_targets import Hit

    hit = Hit(rig.target, "button", "Home", (10, 20, 20, 20), "button")
    c = assistant_fixture(rig, monkeypatch, [hit])
    c.host._dictation_controller = rig.owner
    # Steady -36 dBFS hum (~520 amplitude @ 16-bit PCM) for 1.5 seconds
    hum_chunk = struct.pack("<1024h", *([520] * 1024))  # ~23.2 ms @ 44.1 kHz
    speech_chunk = struct.pack("<1024h", *([9000] * 1024))  # ~-11.2 dBFS speech
    endpoints_seen = []

    def record(path, stop, endpoint):
        # 1. Feed 65 chunks (~1.5s) of steady -36 dBFS fan hum: MUST NOT trigger!
        for _ in range(65):
            assert endpoint(hum_chunk) is None
        # 2. Now speak cleanly (-11 dBFS for ~350ms) then return to hum (~700ms): triggers cleanly!
        for _ in range(15):
            assert endpoint(speech_chunk) is None
        captured = None
        for _ in range(40):
            captured = endpoint(hum_chunk)
            if captured is not None:
                break
        assert captured is not None
        endpoints_seen.append(len(captured))
        path.write_bytes(captured)

    c.host.record_audio = record
    rig.text = "Click Home"
    c.listen()
    if c.worker is not None:
        c.worker.join(2)
    assert endpoints_seen and endpoints_seen[0] > 0
    assert rig.calls == [hit.center]


def test_v01520_snapshot_batch_narration_uipi_notice_and_prepare_capture(rig, monkeypatch):
    from utils import credential_store, task_desktop

    c = rig.cmd
    c.configure(True, True, True, "f8")
    snap0 = c.snapshot()
    assert snap0["batchStep"] == 0
    assert snap0["batchTotal"] == 0
    assert snap0["batchLabel"] == ""
    assert snap0["elevatedNotice"] == ""

    c.set_batch_progress(2, 3, "Typing")
    c.set_elevated_notice("Task Manager runs as Administrator (Windows UIPI).")
    snap1 = c.snapshot()
    assert snap1["batchStep"] == 2
    assert snap1["batchTotal"] == 3
    assert snap1["batchLabel"] == "Typing"
    assert "Administrator" in snap1["elevatedNotice"]

    c.clear_conversation()
    assert c.snapshot()["elevatedNotice"] == ""

    c.set_elevated_notice("Admin window active")
    c.cancel()
    snap2 = c.snapshot()
    assert snap2["batchStep"] == 0 and snap2["batchTotal"] == 0 and snap2["elevatedNotice"] == ""

    # prepare_capture() triggers task_desktop.prefetch_desktop() only when a full-desktop vision route is active & idle
    calls = []
    monkeypatch.setattr(task_desktop, "prefetch_desktop", lambda active_target=None, **kw: calls.append(active_target) or True)
    monkeypatch.setattr(credential_store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr("utils.transcription_backend.get_session_openai_api_key", lambda: None)

    assert c.prepare_capture() is False  # assistant/tasks off
    c.assistant.enabled = True
    c.assistant.tasks = True
    c.planner = "agy.exe"
    c.set_task_provider("helium")
    assert c.prepare_capture() is False  # controls-only Antigravity route does not prefetch desktop
    c.set_decision("synthetic-gemini", 1, False)
    c.set_task_provider("gemini")
    assert not c.prepare_capture()  # no plan confirmation or image permission
    monkeypatch.setattr(credential_store, "gemini_free_confirmed", lambda key: key == "synthetic-gemini")
    c.invalidate_route_key_cache("gemini_free")
    assert c.effective_agent_route() == "gemini_free"
    c.assistant.tasks = True
    assert not c.prepare_capture()
    assert c.set_gemini_scope("window") and not c.prepare_capture()
    assert c.set_gemini_scope("desktop") and c.prepare_capture()
    assert c.set_gemini_scope("text") and not c.prepare_capture()

    c.codex_binary = "codex.exe"
    c._codex_signed_in = True
    c.set_task_provider("")
    assert c.prepare_capture() is True
    assert len(calls) == 2


def _voice_answer(rig, kind="question", *, opted_in=True, voice_input=True):
    c = rig.cmd
    c.host.settings["assistant_voice_followups"] = opted_in
    c.configure(True, True, True, "f8")
    c.assistant.enabled = c.assistant.tasks = True
    c.openai_key = "synthetic"
    job = c.request = voice.Request(1, rig.now, rig.target, voice=voice_input)
    c.phase = "checking"
    c.record_conversation(goal="Read the report", reply="Which file?", kind=kind)
    c._finish(job, "Replied")
    return c


@pytest.mark.parametrize("kind,enabled,spoken", [
    ("question", False, True), ("question", True, False), ("done", True, True),
    ("paused", True, True), ("reply", True, False),
])
def test_no_followup_without_opted_in_spoken_question_or_reply(rig, kind, enabled, spoken):
    c = _voice_answer(rig, kind, opted_in=enabled, voice_input=spoken)
    assert not c.assistant.live and not c.snapshot()["followupActive"]


@pytest.mark.parametrize("reason", ["timeout", "dock", "provider", "disabled", "unhealthy", "cleared"])
def test_automatic_followup_window_is_bounded_and_discarded_before_transcription(rig, monkeypatch, reason):
    c = _voice_answer(rig)
    c.host.RATE = 16000
    pending = threading.Event()
    def record(path, stop, endpoint):
        pending.set()
        assert stop.wait(3)
        path.write_bytes(b"unsubmitted" * 400)
    c.host.record_audio = record
    recognitions = []
    monkeypatch.setattr(voice, "recognize", lambda *_: recognitions.append(True))
    rig.now += .5
    assert c.start(continuing=True) and pending.wait(1)
    job = c.request
    assert job.timed_followup
    rig.now += 4
    c.poll()
    assert c.snapshot()["followupSeconds"] == 8
    if reason == "timeout":
        rig.now += 8
    elif reason == "disabled":
        c.host.settings["assistant_voice_followups"] = False
    elif reason == "provider":
        c.task_provider = "helium"
    elif reason == "dock":
        c.dock_rect = 10, 10, 200, 50
        rig.owner._click(30, 25, SimpleNamespace(name="left"), True)
    elif reason == "cleared":
        c.clear_conversation()
    c.poll(healthy=reason != "unhealthy")
    c.worker.join(2)
    assert job.stop.is_set() and job.cancelled.is_set()
    assert not c.busy() and not c.assistant.live and not c.followup_until
    assert not recognitions
    if reason == "cleared" or reason == "provider":
        assert c.conversation_context() is None
    else:
        assert c.conversation_context()["pending_question"] == "Which file?"


def test_manual_type_during_restart_gap_does_not_turn_mic_back_on(rig, monkeypatch):
    c = _voice_answer(rig)
    monkeypatch.setattr(c, "_spawn", lambda job, _handler: None)
    assert c.followup_until
    assert c.run_text("Quarter two")
    assert not c.assistant.live and not c.followup_until
    assert c.request.route == "Typed" and not c.request.voice
    assert c.conversation_context()["pending_question"] == "Which file?"
    c.cancel()
    assert not c.snapshot()["hasConversation"]


@pytest.mark.parametrize("change", ["move", "covered", "closed", "protected"])
def test_annotation_owner_recheck_clears_stale_marks_without_capturing_pixels(rig, monkeypatch, change):
    from utils import screen_windows as win, screen_vision
    from utils.guide_session import Guide
    from utils.command_intents import Unavailable
    c = rig.cmd
    c.configure(True, True, True, "f8")
    c.guide = Guide("Show me", "gemini", rig.now)
    initial = (0, 0, 1024, 768)
    view = SimpleNamespace(window_bounds={(101, 50): initial})
    mark = dict(kind="callout", targetRect=[150, 160, 40, 40], text="Choose here")
    checks = []
    monkeypatch.setattr(win, "window_at", lambda pt: (101, 50, "Chrome", "Private window title"))
    monkeypatch.setattr(win, "bounds", lambda w: checks.append(w.hwnd) or initial)
    monkeypatch.setattr(win, "visible", lambda w, p: True)
    monkeypatch.setattr(screen_vision, "capture", lambda *a, **k: pytest.fail("unexpected screenshot"))
    assert c.set_annotations([mark, mark], observation=view)
    assert "Private window title" not in repr(c._anchors) + repr(c.snapshot())
    assert len(checks) == 1  # Deduplicated per window.
    rig.now += .10
    c.poll()
    assert len(checks) == 1 and c.annotations
    if change == "covered":
        monkeypatch.setattr(win, "visible", lambda w, p: False)
    elif change == "move":
        monkeypatch.setattr(win, "bounds", lambda w: (200, 0, 1224, 768))
    else:
        def unavailable(w):
            raise Unavailable("Access restricted") if change == "protected" else OSError("Gone")
        monkeypatch.setattr(win, "bounds", unavailable)
    rig.now += .25
    c.poll()
    assert not c.annotations and not c._anchors and "Check screen" in c.guide.notice
    assert not c.request and not rig.calls


def test_annotation_wrong_owner_late_poll_and_physical_input(rig, monkeypatch):
    from utils import screen_windows as win
    from utils import annotations as ann
    c = rig.cmd
    c.configure(True, True, True, "f8")
    view = SimpleNamespace(window_bounds={(101, 50): (0, 0, 1024, 768)})
    original = dict(kind="box", rect=[100, 100, 40, 20], text="First")
    monkeypatch.setattr(win, "window_at", lambda p: (101, 90, "Other", ""))
    assert not c.set_annotations([original], observation=view)
    assert not c.annotations
    view.window_bounds[(101, 90)] = (0, 0, 1024, 768)
    view.hits = {1: SimpleNamespace(window=rig.target)}
    assert not c.set_annotations([dict(original, element=1)], observation=view)
    assert not c.annotations
    monkeypatch.setattr(win, "window_at", lambda p: (101, 50, "Chrome", ""))
    monkeypatch.setattr(win, "bounds", lambda w: (0, 0, 1024, 768))
    monkeypatch.setattr(win, "visible", lambda w, p: True)
    assert c.set_annotations([original], observation=view)
    replacement = dict(original, text="Replacement")

    def late_result(_anchors):
        c.set_annotations([replacement])
        return False

    monkeypatch.setattr(ann, "anchors_current", late_result)
    rig.now += 1
    c.poll()
    assert c.annotations == [replacement]
    c.marks_after_input()
    assert not c.annotations


def test_v0161_pinned_annotations_bypass_ttl_and_expose_snapshot_counts(rig):
    c = rig.cmd
    c.configure(True, True, True, "f8")
    pinned = {"id": "p1", "kind": "circle", "screen": 1, "rect": [10, 10, 40, 40], "pin": True, "spotlight": True}
    temp = {"id": "t1", "kind": "box", "screen": 1, "rect": [80, 10, 40, 40], "pin": False}
    assert c.set_annotations([pinned, temp], ttl=45.0) is True
    snap = c.snapshot()
    assert snap["pinnedAnnotationCount"] == 1 and snap["hasPinnedAnnotations"] is True

    # Advancing past 45s TTL expires ONLY non-pinned mark; pinned mark stays alive!
    rig.now += 50.0
    c.poll()
    assert [m["id"] for m in c.annotations] == ["p1"]
    assert c.snapshot()["pinnedAnnotationCount"] == 1

    # clear_annotations(keep_pinned=True) preserves pinned mark; explicit clear_annotations() / cancel() removes ALL
    c.clear_annotations(keep_pinned=True)
    assert [m["id"] for m in c.annotations] == ["p1"]
    c.clear_annotations()
    assert c.annotations == []
    assert c.snapshot()["pinnedAnnotationCount"] == 0 and c.snapshot()["hasPinnedAnnotations"] is False


def test_v0161_throttled_cli_probe_badges_and_zero_token_test_agent_route(rig, monkeypatch, tmp_path):
    from utils import command_planner, route_health, task_codex, task_gemini, task_openai

    c = rig.cmd
    c.route_health = route_health.RouteHealthTracker(
        ledger=route_health.SpendLedger(tmp_path / "vc-spend.sqlite3"),
        clock=lambda: rig.now,
    )
    monkeypatch.setattr(voice.credential_store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr(voice.credential_store, "load_openai_api_key", lambda: None)
    monkeypatch.setattr(voice.credential_store, "load_decision", lambda: None)

    # 1. Unconfigured gemini_free shows "Key needed" (NOT "Not signed in"!)
    snap0 = c.agent_routing_snapshot(force_keys=True)
    by0 = {r["id"]: r for r in snap0["routes"]}
    assert by0["gemini_free"]["statusLabel"] == "Key needed"
    assert by0["gemini_paid"]["statusLabel"] == "Opt-in required"
    assert snap0["probingCli"] is False

    # 2. Throttled async probe runs once, skips within 60s when force=False, runs when force=True
    probe_calls = []
    done_ev = threading.Event()
    monkeypatch.setattr(task_codex, "executable", lambda: "")
    monkeypatch.setattr(command_planner, "executable", lambda: "agy.exe")
    monkeypatch.setattr(command_planner, "login_status", lambda b: (False, "Not signed in to Antigravity CLI."))

    def spy_refresh():
        probe_calls.append(rig.now)
        voice.Commands.refresh_route_probes(c)

    monkeypatch.setattr(c, "refresh_route_probes", spy_refresh)
    assert c.probe_cli_routes_async(force=False, min_interval_s=60.0, on_done=done_ev.set) is True
    assert done_ev.wait(4)
    assert len(probe_calls) == 1
    assert c.probe_cli_routes_async(force=False, min_interval_s=60.0) is False  # Throttled!
    snap1 = c.agent_routing_snapshot()
    by1 = {r["id"]: r for r in snap1["routes"]}
    assert by1["openai_sub"]["statusLabel"] == "CLI not installed"
    assert by1["antigravity_sub"]["statusLabel"] == "Not signed in"

    done_ev2 = threading.Event()
    assert c.probe_cli_routes_async(force=True, on_done=done_ev2.set) is True
    assert done_ev2.wait(4)
    assert len(probe_calls) == 2

    # 3. Zero-token test_agent_route enforces Paid Opt-In billing lock locally (ZERO network call!)
    monkeypatch.setattr(task_openai, "test_connection", lambda *a, **kw: pytest.fail("must not call network"))
    res_locked = c.test_agent_route("openai_paid")
    assert res_locked["lastTestOk"] is False
    assert "Paid Opt-In" in res_locked["lastTestLabel"]

    # 4. Zero-token test_agent_route succeeds on opted-in/free routes & clears stale auth_failed
    c.agent_keys = {"gemini_free": "AIza-test-free"}
    c.route_health.record_error("gemini_free", route_health.ProviderError("gemini_free", "auth_failed", "Bad key"))
    monkeypatch.setattr(task_gemini, "test_connection", lambda key, model, route_id="gemini_free": (True, "Model listed · 120 ms", 120))
    res_gem = c.test_agent_route("gemini_free")
    assert res_gem["lastTestOk"] is True and "Model listed" in res_gem["lastTestLabel"] and res_gem["lastTestMs"] == 120
    snap2 = c.agent_routing_snapshot()
    gem_row = next(r for r in snap2["routes"] if r["id"] == "gemini_free")
    assert gem_row["status"] == "tier_unconfirmed" and not gem_row["eligible"]
    assert gem_row["lastTestOk"] is True and gem_row["lastTestMs"] == 120
    monkeypatch.setattr(voice.credential_store, "gemini_free_confirmed", lambda key: key == "AIza-test-free")
    assert c.route_health_map(c.route_availability(force=True))["gemini_free"] == "ready"

    # 5. Antigravity test_agent_route surfaces dual-bucket 0% quota accurately
    monkeypatch.setattr(command_planner, "login_status", lambda b: (True, "Signed in"))
    monkeypatch.setattr(command_planner, "usage_status", lambda b: {"ok": True, "remainingPct": 0, "resetIso": "2026-12-31T03:20:54Z", "summary": "0% remaining"})
    res_agy = c.test_agent_route("antigravity_sub")
    assert res_agy["lastTestOk"] is False and "0%" in res_agy["lastTestLabel"]
    agy_row = next(r for r in c.agent_routing_snapshot()["routes"] if r["id"] == "antigravity_sub")
    assert agy_row["status"] == "quota_exhausted" and agy_row["quotaRemainingPct"] == 0
    # Passive probes/tests must never resurrect legacy `planner` / `helium` after user forgot Helium
    assert c.planner == "" and c.snapshot()["helium"] is False


def test_v0162_pinned_marks_survive_anchor_recheck_and_recent_runs_ring_buffer(rig, monkeypatch):
    import json
    from utils import annotations as ann, screen_windows as win
    from utils.task_trace import RunTrace

    c = rig.cmd
    c.configure(True, True, True, "f8")

    # 1. _check_anchors() drops stale unpinned mark while keeping pin=True mark alive!
    view = SimpleNamespace(window_bounds={(101, 50): (0, 0, 1024, 768)})
    monkeypatch.setattr(win, "window_at", lambda pt: (101, 50, "Chrome", "") if pt[0] < 500 else None)
    monkeypatch.setattr(win, "bounds", lambda target: (0, 0, 1024, 768))
    monkeypatch.setattr(win, "visible", lambda target, pt: True)
    marks = [
        {"id": "temp1", "kind": "box", "rect": [100, 100, 60, 30], "pin": False},
        {"id": "pin1", "kind": "callout", "targetRect": [800, 100, 10, 10], "text": "Keep me", "pin": True},
    ]
    assert c.set_annotations(marks, observation=view) is True
    assert [m["id"] for m in c.annotations] == ["temp1", "pin1"]

    # Window moves -> _check_anchors clears temp1 ONLY, pin1 survives!
    monkeypatch.setattr(ann, "anchors_current", lambda _a: False)
    rig.now += 1.0
    c.poll()
    assert [m["id"] for m in c.annotations] == ["pin1"]
    assert c.snapshot()["pinnedAnnotationCount"] == 1

    # 2. recentRuns 15-run in-memory ring buffer + diagnostic_bundle() strictly content-free
    c.assistant.enabled = c.assistant.tasks = True
    for i in range(18):
        job = c.request = voice.Request(i + 1, rig.now, rig.target)
        tr = RunTrace("gemini_free", "run", model="gemini-3.5-flash-lite", vision_preferred=(i % 2 == 0))
        with tr.track("plan"):
            pass
        job.task = SimpleNamespace(trace=tr, recoveries=0, refreshes=0, ask_only=False, guide=None)
        job.answer_kind = "done"
        c._finish(job, f"Completed #{i}")
        rig.now += 1.0

    snap = c.snapshot()
    assert len(snap["recentRuns"]) == 15
    assert snap["recentRuns"][0]["routeId"] == "gemini_free"
    assert snap["recentRuns"][0]["model"] == "gemini-3.5-flash-lite"
    assert snap["recentRuns"][0]["costTier"] == "free"
    assert snap["recentRuns"][0]["mode"] == "task"

    bundle = json.loads(c.diagnostic_bundle())
    assert bundle["appVersion"] and bundle["platform"]
    assert len(bundle["recentRuns"]) == 15
    assert len(bundle["routingSummary"]["routes"]) == 5
    assert "Completed #" not in json.dumps(bundle)

    assert c.clear_activity() is True
    assert c.snapshot()["recentRuns"] == []


def test_v0163_session_prompt_history_telemetry_snapshot_and_prepare_capture(rig, monkeypatch, tmp_path):
    import json
    from utils import route_health, task_desktop

    c = rig.cmd
    c.configure(True, True, True, "f8")
    c.assistant.enabled = c.assistant.tasks = True
    c.route_health = route_health.RouteHealthTracker(
        ledger=route_health.SpendLedger(tmp_path / "v0163-vc-spend.sqlite3"),
    )

    # Stub propose so run_text completes instantaneously without external calls
    monkeypatch.setattr(c, "propose", lambda job, text: c._finish(job, "Done"))

    # 1. Prompt history records oldest -> newest, dedupes consecutive duplicates, caps at 20,
    #    skips internal require_guide prompts, and NEVER leaks into snapshot() or diagnostic_bundle()!
    for prompt in ["Open Calculator", "Open Calculator", "Summarize this page"]:
        assert c.run_text(prompt) is True
        c.worker.join(2)

    ph = c.prompt_history_state()
    assert ph["promptHistory"] == ["Open Calculator", "Summarize this page"]
    assert ph["lastPrompt"] == "Summarize this page"
    # Privacy invariant: user prompt text MUST NEVER appear in snapshot() or diagnostic_bundle()
    assert "Summarize this page" not in repr(c.snapshot())
    assert "Summarize this page" not in c.diagnostic_bundle()

    # Cap at 20 entries (oldest dropped)
    for i in range(25):
        assert c.run_text(f"Prompt number {i}") is True
        c.worker.join(2)
    ph2 = c.prompt_history_state()
    assert len(ph2["promptHistory"]) == 20
    assert ph2["promptHistory"][0] == "Prompt number 5"
    assert ph2["promptHistory"][-1] == "Prompt number 24"
    assert ph2["lastPrompt"] == "Prompt number 24"

    # Internal Guide prompts (require_guide is not None) are NOT added to user prompt history
    from utils.guide_session import Guide
    g = Guide("Guide goal", "openai", rig.now)
    c.guide = g
    assert c.run_text("Check the current screen.", require_guide=g) is True
    c.worker.join(2)
    assert c.prompt_history_state()["lastPrompt"] == "Prompt number 24"
    c.guide = None

    # 2. prepare_capture(active_target) forwards pre-focus target cleanly to prefetch_desktop()
    c.codex_binary = "codex.exe"
    c._codex_signed_in = True
    seen_targets = []
    monkeypatch.setattr(
        task_desktop,
        "prefetch_desktop",
        lambda active_target=None, **kw: seen_targets.append((active_target, kw)) or True,
    )
    assert c.prepare_capture(rig.target) is True
    assert seen_targets and seen_targets[0][0] is rig.target

    # 3. agent_routing_snapshot() exposes all 9 new telemetry & budget fields on every route
    c.route_health.record_success("openai_sub", latency_ms=1400)
    ar_snap = c.agent_routing_snapshot()
    required_keys = {
        "avgLatencyMs", "lastLatencyMs", "successRatePct", "recentSuccesses", "recentFailures",
        "budgetUsagePct", "budgetWarning", "promoDaysLeft", "promoExpiringSoon",
    }
    for row in ar_snap["routes"]:
        assert required_keys <= set(row.keys())
    sub_row = next(r for r in ar_snap["routes"] if r["id"] == "openai_sub")
    assert sub_row["avgLatencyMs"] == 1400 and sub_row["lastLatencyMs"] == 1400
    assert sub_row["successRatePct"] == 100 and sub_row["recentSuccesses"] == 1

    # 4. configure(False, ...) wipes session prompt history completely
    c.configure(False, False, False, "f8")
    assert c.prompt_history_state() == {"promptHistory": [], "lastPrompt": ""}


def test_v0166_set_planner_preserves_tasks_and_continuous_listening_survives_finish_90s_and_dictation(rig, monkeypatch):
    from utils import credential_store

    c = rig.cmd
    monkeypatch.setattr(credential_store, "has_agent_api_key", lambda rid: False)
    monkeypatch.setattr(credential_store, "load_agent_api_key", lambda rid: None)
    monkeypatch.setattr(voice.command_planner, "executable", lambda: "fake-agy.exe")
    c.configure(True, True, True, "f8")
    c.assistant.enabled = True
    c.codex_binary = "codex.exe"
    c._codex_signed_in = True
    c.assistant.tasks = True

    # 1. Reconnecting saved Helium via set_planner() MUST NOT wipe assistant.tasks or passive assistant.live!
    c.host.settings["assistant_start_listening"] = True
    c.assistant.live = True
    c.set_planner("")
    assert c.assistant.tasks is True and c.assistant.live is True
    c.set_planner("fake-agy.exe")
    assert c.planner == "fake-agy.exe"
    assert c.assistant.tasks is True and c.assistant.live is True

    # Even when passive continuous listening is already in phase=="listening" (no task),
    # set_planner() succeeds cleanly without interrupting or clearing assistant.live!
    passive_job = c.request = voice.Request(10, rig.now, rig.target, voice=True)
    c.phase = "listening"
    c.set_planner("fake-agy.exe")
    assert c.assistant.live is True and c.request is passive_job
    c.request = None
    c.phase = "idle"
    c.host.settings["assistant_start_listening"] = False
    c.assistant.live = False

    # Clearing Helium when NO other route is ready DOES clear assistant.tasks safely
    c._codex_signed_in = False
    c.set_planner("")
    assert c.assistant.tasks is False
    c._codex_signed_in = True
    c.assistant.tasks = True

    # 2. Continuous listening (assistant_start_listening=True):
    #    - survives _finish() even when speech wasn't recognized (phase=="recognizing")
    c.host.settings["assistant_start_listening"] = True
    c.assistant.live = True
    job_rec = c.request = voice.Request(1, rig.now, rig.target, voice=True)
    job_rec.released = rig.now
    c.phase = "recognizing"
    c._finish(job_rec, "No speech detected.")
    assert c.assistant.live is True and c.request is None

    # 3. At 90s idle silence in continuous mode, poll() silently recycles without killing assistant.live!
    job_idle = c.request = voice.Request(2, rig.now, rig.target, voice=True)
    c.phase = "listening"
    c.assistant.live = True
    rig.now += 91.0
    c.poll(healthy=True)
    assert job_idle.cancelled.is_set() and job_idle.stop.is_set()
    assert c.request is None
    assert c.assistant.live is True
    assert c.listen_after > rig.now
    assert "paused after inactivity" not in c.message.casefold()

    # When assistant_start_listening=False, 90s inactivity still pauses hands-free as before
    c.host.settings["assistant_start_listening"] = False
    job_optout = c.request = voice.Request(3, rig.now, rig.target, voice=True)
    c.phase = "listening"
    c.assistant.live = True
    rig.now += 91.0
    c.poll(healthy=True)
    assert c.assistant.live is False and "paused after inactivity" in c.message.casefold()

    # 4. yield_listening_for_dictation() yields mic immediately & marks resume flag; explicit cancel clears both
    c.host.settings["assistant_start_listening"] = True
    c.assistant.live = True
    job_mic = c.request = voice.Request(4, rig.now, rig.target, voice=True)
    c.phase = "listening"
    assert c.yield_listening_for_dictation() is True
    assert job_mic.stop.is_set() and job_mic.cancelled.is_set()
    assert c.request is None and c.assistant.live is False
    assert c._resume_live_after_dictation is True

    # Explicit pause_listening() / cancel() clears the resume flag permanently
    c.pause_listening()
    assert c._resume_live_after_dictation is False and c.assistant.live is False


def test_v0167_approval_mode_pointer_events_gemini_all_alias_and_voice_queue(rig, monkeypatch):
    c = rig.cmd
    c.configure(True, True, True, "f8")
    c.assistant.enabled = True

    # 1. Approval mode + Gemini "all" alias + pointer event snapshot fields
    assert c.set_approval_mode("none") == "none"
    assert c.snapshot()["approvalMode"] == "none"
    with pytest.raises(ValueError):
        c.set_approval_mode("bogus")
    assert c.set_gemini_scope("all") is True
    assert c.assistant.gemini_scope == "desktop"
    c.emit_pointer_event((640, 360), "rightclick")
    snap = c.snapshot()
    assert snap["pointerTarget"] == [640, 360]
    assert snap["pointerKind"] == "rightclick"
    assert snap["pointerEventSeq"] == 1

    # 2. Voice prompt queue stays strictly outside snapshot()/diagnostic_bundle() (privacy!)
    #    and auto-launches the next queued prompt as soon as the current task finishes cleanly!
    launched = []
    done_evt = threading.Event()

    def fake_propose(job, text):
        launched.append(text)
        c._finish(job, "Completed")
        if len(launched) >= 2:
            done_evt.set()

    monkeypatch.setattr(c, "propose", fake_propose)
    active_job = c.request = voice.Request(1, rig.now, rig.target, voice=True)
    assert c.enqueue_prompt("Open Notepad and write hello") is True
    assert c.enqueue_prompt("Then maximize Notepad") is True
    assert c.snapshot()["queuedCount"] == 2
    assert c.queue_state()["queuedPrompts"] == ["Open Notepad and write hello", "Then maximize Notepad"]
    assert "Open Notepad and write hello" not in repr(c.snapshot())
    assert "Open Notepad and write hello" not in c.diagnostic_bundle()

    assert c.remove_queued(1) is True
    assert c.queue_state()["queuedPrompts"] == ["Open Notepad and write hello"]

    # Enqueue a second item so chaining runs cleanly; finish active_job -> auto-launches queued prompts!
    assert c.enqueue_prompt("Second queued command") is True
    c._finish(active_job, "First done")
    assert done_evt.wait(3.0)
    assert launched == ["Open Notepad and write hello", "Second queued command"]
    assert c.snapshot()["queuedCount"] == 0

    # 3. Stop phrase while a task is running cancels immediately instead of queuing
    busy_job = c.request = voice.Request(9, rig.now, rig.target, voice=True)
    assert c.enqueue_prompt("stop that") is True
    assert busy_job.cancelled.is_set()
    assert c.snapshot()["queuedCount"] == 0

    # 4. clear_queue() empties pending prompts cleanly
    c.request = voice.Request(10, rig.now, rig.target, voice=True)
    assert c.enqueue_prompt("Pending item") is True
    assert c.clear_queue() == 1
    assert c.snapshot()["queuedCount"] == 0
    c.cancel()
