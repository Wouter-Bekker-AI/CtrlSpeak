"""Exercise real pointer input only on disposable GitHub Windows runners."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def wait_for_fixture_tabs(proc, desktop, windows, win, run, wait, user32):
    """Bring only our isolated profile to the foreground, then verify both real UIA tabs."""
    # Windows can keep our Qt window in front of the newly started browser.
    # Grant foreground rights to this child only. Do not use an arbitrary
    # browser that happens to have the focus on the runner.
    user32.AllowSetForegroundWindow(proc.pid)
    state = {}
    for attempt in range(75):
        wait(200)
        if proc.poll() is not None:
            raise AssertionError(f"Fixture browser exited early ({proc.returncode})")
        active = desktop.foreground()
        state["foreground"] = (active.app, active.pid) if active else None
        if not active or active.pid != proc.pid or active.app not in ("Chrome", "Edge"):
            if attempt % 4 == 0:
                launched = [row for row in windows.inventory(active)[0] if row.target.pid == proc.pid]
                own = [row for row in launched if row.target.app in ("Chrome", "Edge")]
                state["own_windows"] = len(own)
                state["unclassified"] = len(launched) - len(own)
                if hasattr(proc, "_handle"):
                    # Instant diagnostic only. Don't extend the readiness deadline.
                    state["input_idle"] = user32.WaitForInputIdle(ctypes.c_void_p(int(proc._handle)), 0)
                if len(own) == 1:
                    hwnd = ctypes.c_void_p(own[0].target.hwnd)
                    if own[0].minimized:
                        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                    windows._force_foreground(user32, hwnd)
            continue
        found = run(win.elements, active, True)
        state["tabs"] = len(found)
        # The files appear in UIA before the HTML titles are available.
        matches = [sum(title in hit.name for hit in found)
                   for title in ("Research notes - YouTube", "Property24 - City map")]
        state["loaded"] = matches
        if len(found) == 2 and matches == [1, 1] and all(
                any(t in hit.name for t in ("Research notes - YouTube", "Property24 - City map"))
                for hit in found):
            return active, found
    raise AssertionError(f"Expected two loaded local browser tabs (pid={proc.pid}, {state})")


def launch_fixture_browser(root):
    # Chrome is given a new profile and two inert local HTML documents, no account.
    browser = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
    if not browser.exists():
        browser = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe"
    pages = []
    for index, title in enumerate(["Property24 - City map", "Research notes - YouTube"]):
        page = root / ("fixture" + str(index) + ".html")
        page.write_text("<title>" + title + "</title><button>Violet Observatory</button>" +
                        '<form onsubmit="event.preventDefault();document.title=\'Results for \'+this.q.value;'
                        'document.getElementById(\'out\').textContent=document.title">'
                        '<input name="q" aria-label="City search"><button>Search</button></form><h2 id="out"></h2>')
        pages.append(page.as_uri())
    # Hosted Windows runners have no physical GPU. Avoid cold-start GPU
    # initialization and background extensions, while retaining Chrome's
    # sandbox, actual visible window, native UIA and local form handler.
    profile = root / "browser-data"
    profile.mkdir()
    print("Starting isolated browser", browser.name, "with software rendering", flush=True)
    return subprocess.Popen([str(browser), "--user-data-dir=" + str(profile),
                             "--no-first-run", "--no-default-browser-check", "--disable-sync",
                             "--disable-gpu", "--disable-extensions", "--disable-background-mode",
                             "--disable-background-networking", "--disable-component-update",
                             "--force-renderer-accessibility", "--disable-default-apps", "--start-maximized", "--new-window",
                             "--disable-features=ChromeWhatsNewUI,PrivacySandboxSettings4", *pages])


def verify_field_handoff(run):
    """Two real UIA edits share one Qt HWND. Only the first may receive text."""
    from PySide6.QtWidgets import QWidget, QLineEdit, QVBoxLayout
    from PySide6.QtTest import QTest
    from utils import command_desktop as desktop, task_desktop as desk
    from utils.command_intents import Unavailable

    panel = QWidget()
    panel.setWindowTitle("CtrlSpeak field handoff fixture")
    form = QVBoxLayout(panel)
    draft, recipient = QLineEdit(), QLineEdit()
    for editor, name in ((draft, "Draft"), (recipient, "Recipient")):
        editor.setAccessibleName(name)
        form.addWidget(editor)
    try:
        panel.show()
        panel.activateWindow()
        draft.setFocus()
        QTest.qWait(350)
        target = desktop.foreground()
        assert target and target.pid == os.getpid() and target.hwnd == int(panel.winId()), target
        original = run(desk.focused, target)
        assert original[0] and original[1] == "edit", original

        def type_in_draft():
            return desk.type_focused("fixture", lambda: desk.same(target, desktop.foreground()),
                                     lambda pt: None, expected=original)

        run(type_in_draft)
        QTest.qWait(100)
        assert draft.text() == "fixture" and not recipient.text()
        recipient.setFocus()
        QTest.qWait(100)
        next_target = desktop.foreground()
        assert desk.same(target, next_target)
        focused = run(desk.focused, next_target)
        assert focused[1] == "edit" and focused != original, (focused, original)
        try:
            run(type_in_draft)
        except Unavailable as exc:
            assert "focus changed" in str(exc), exc
        else:
            raise AssertionError("Input followed focus to a sibling field")
        QTest.qWait(100)
        assert draft.text() == "fixture" and not recipient.text()
        print("Windows UIA typed only in the intended edit and rejected its sibling", flush=True)
    finally:
        panel.close()


def verify_window_changes():
    """Use actual DWM rectangles and transient captures of two disposable Qt windows."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget
    from PySide6.QtTest import QTest
    from utils import command_desktop, screen_vision, screen_windows, task_desktop, task_evidence

    left, right = QWidget(), QWidget()
    try:
        for widget, x in ((left, 48), (right, 376)):
            widget.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
            widget.setWindowTitle("CtrlSpeak synthetic progress check")
            widget.setGeometry(x, 54, 244, 172)
            widget.setStyleSheet("background-color: white")
            widget.show()
        QTest.qWait(200)
        targets = [command_desktop.Target(int(widget.winId()), os.getpid(), 0, "Fixture")
                   for widget in (left, right)]
        a, b = (screen_windows.bounds(t) for t in targets)
        assert a[2] < b[0], (a, b)
        frame = (a[0], min(a[1], b[1]), b[2], max(a[3], b[3]))
        other = task_evidence.identity(targets[1])

        def observe():
            image = screen_vision.capture(frame)
            return task_desktop.View(targets[0], frame, None, {}, {"controls": []}, image, (),
                                     scope="desktop", raw_image=image, raw_bounds=frame, target_bounds=a,
                                     window_bounds={other: b})

        first = observe()
        right.setStyleSheet("background-color: black")
        right.repaint()
        QTest.qWait(180)
        second = observe()
        assert first.changed(second), "Background fixture did not repaint"
        assert not task_evidence.compare(first, second)[0], "Unrelated activity advanced a task"
        assert task_evidence.compare(first, second, owner=other)[1] > .8
        left.setStyleSheet("background-color: black")
        left.repaint()
        QTest.qWait(180)
        assert task_evidence.compare(second, observe())[1] > .8
        print("Windows physical capture accepted target changes and ignored the adjacent window", flush=True)
    finally:
        left.close()
        right.close()


def verify(root):
    from PySide6.QtWidgets import QApplication, QTabWidget, QPushButton, QCheckBox, QVBoxLayout, QWidget
    from PySide6.QtTest import QTest, QSignalSpy
    from utils import screen_windows as win, command_desktop as desktop
    from utils.screen_targets import interpret
    from utils.command_panel import CommandPanel
    from utils.dictation_integration import DesktopDictationController
    from utils.voice_commands import Commands
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch

    # This exercises the shipping native speech entry point without an audio
    # device, a network provider or any sound played on the runner.
    def synthesize(text):
        return subprocess.run([str(win.reader()), "speak-test"], input=text.encode("utf-8"),
                              capture_output=True, timeout=25, check=False)

    bad = synthesize("<speak>Not accepted as markup.</speak>")
    assert bad.returncode == 5 and not bad.stdout
    rendered = synthesize("CtrlSpeak. Which window did you mean?")
    if rendered.returncode == 6:
        import winreg
        path = r"SOFTWARE\Microsoft\Speech\Voices\Tokens"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as tokens:
            names = [winreg.EnumKey(tokens, idx) for idx in range(winreg.QueryInfoKey(tokens)[0])]
        assert not any(name.upper().startswith(("TTS_MS_", "MSTTS_V")) for name in names)
        print("Windows has no installed desktop voice. Verified text-only fallback and markup rejection.", flush=True)
    else:
        assert rendered.returncode == 0, (rendered.returncode, rendered.stderr[:120])
        assert int(rendered.stdout) > 1000
        print("Windows local voice rendered into memory. Bytes", int(rendered.stdout), flush=True)

    app = QApplication.instance() or QApplication(["screen-fixture"])

    def run(fn, *args):
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(fn, *args)
            while not task.done():
                app.processEvents()
                time.sleep(.01)
            return task.result()

    def point(phrase):
        target = desktop.foreground()
        assert target and target.hwnd == int(tabs.winId()), target
        rows = run(win.locate, target, interpret(phrase), lambda: True)
        assert len(rows) == 1, (phrase, rows)
        result = run(win.dispatch, rows[0], lambda: desktop.foreground() == target, lambda p: None)
        print("Native Windows", phrase, result, flush=True)
        QTest.qWait(200)

    # The GitHub runner can be elevated. Limit its test exception to the
    # disposable process IDs below. Product builds never relax this check.
    from utils.dictation_integration import desktop_target
    pids = {os.getpid()}
    print("Desktop ready", bool(desktop_target()), "ordinary process", win._ordinary_process(os.getpid()))
    permission = patch.object(win, "_ordinary_process", lambda pid: pid in pids)
    permission.start()
    def record(path, stop, **kwargs):
        assert stop.wait(3)
        path.write_bytes(b"fixture"*32)

    host = SimpleNamespace(settings={}, client_enabled=True, RATE=44100, record_audio=record,
        _set_pyaudio_capture_pending=lambda value: None, _transcription_state_lock=threading.RLock(),
        is_transcription_busy=lambda: False, create_recording_file_path=lambda: root / "synthetic.wav",
        cleanup_recording_file=lambda path: path.unlink(missing_ok=True))
    cmd = host.commands = Commands(host, desktop)
    owner = DesktopDictationController(host)
    owner.mouse_ready = True
    owner.mouse = SimpleNamespace(is_alive=lambda: True)
    cmd.configure(True, True, True, "f8")
    cmd.assistant.enabled = True
    overlay = CommandPanel(cmd)

    seen_stages = set()

    def speak(text, expected="Verified", *, pointer=True):
        def spin():
            cmd.poll()
            overlay.refresh()
            app.processEvents()
            dock = overlay.dock.rootObject()
            if dock.property("taskActivity") and overlay.dock.isVisible():
                assert not (overlay.last or {}).get("heard")
                seen_stages.add(dock.property("taskPhase"))
            time.sleep(.014)

        with patch("utils.voice_commands.recognize", lambda *a: (text, "Synthetic")):
            assert owner.command_edge("f8", True)
            until = time.monotonic()+.4
            while time.monotonic()<until:
                spin()
            assert owner.command_edge("f8", False)
            end = time.monotonic()+(55 if cmd.assistant.tasks else 20)
            orb = False
            while cmd.busy() and time.monotonic()<end:
                spin()
                orb |= overlay.pointer.isVisible()
            spin()
            print("Assistant path", text, cmd.phase, cmd.message, "cursor", orb, flush=True)
            assert cmd.phase == "result" and (orb or not pointer) and cmd.message.startswith(expected), cmd.message
            assert overlay.dock.isVisible()

    tabs = QTabWidget()
    tabs.resize(680, 370)
    first = QPushButton("Landing")
    second = QPushButton("Violet Observatory")
    counts = []
    second.clicked.connect(lambda: counts.append(1))
    tabs.addTab(first, "Project Timber")
    tabs.addTab(second, "Research notes - YouTube")
    third = QPushButton("Third")
    third.clicked.connect(lambda: counts.append(3))
    tabs.addTab(third, "Property24 - City map")
    tabs.setWindowTitle("Lunar Ledger")
    tabs.show()
    tabs.activateWindow()
    first.setFocus()
    QTest.qWait(600)
    point("click on the YouTube tab")
    assert tabs.currentIndex() == 1
    point("click the Project Timber tab")
    assert tabs.currentIndex() == 0
    speak("Click the YouTube tab then click Violet Observatory", "Click sent · Native button")
    QTest.qWait(200)
    assert counts == [1]
    speak("go to property 24 tab")
    assert tabs.currentIndex() == 2 and counts == [1]
    speak("Go back to the tab I was using")
    assert tabs.currentIndex() == 1
    speak("Go to Property 24 tab")
    speak("Show numbers", "Say", pointer=False)
    assert overlay.numbers and all(v.isVisible() for v in overlay.numbers.values())
    print("Badge pages", [[(h.name, h.role) for h, x, y in page] for page in cmd.assistant.pages], flush=True)
    page, pick = next((p, i) for p, badges in enumerate(cmd.assistant.pages)
                      for i, (hit, _, _) in enumerate(badges, 1)
                      if hit.name == "Third" and hit.role == "button")
    for _ in range(page):
        speak("Next page", "Page", pointer=False)
    speak("Click number " + str(pick), "Click sent")
    QTest.qWait(200)
    assert counts == [1, 3] and not overlay.numbers
    from utils.screen_vision import read_text, capture
    box = win.bounds(desktop.foreground())
    try:
        lines = run(read_text, capture(box))
        print("OCR passes", len(lines), "lines", flush=True)
        assert lines
    except Exception as e:
        print("OCR check", type(e).__name__, str(e), flush=True)
        raise
    from utils import desktop_windows as windows
    active = desktop.foreground()
    rows, screens = run(windows.inventory, active)
    print("Window inventory", [(w.title, w.display.number) for w in rows], flush=True)
    assert any(w.title == "Lunar Ledger" for w in rows)
    number = next(w.display.number for w in rows if w.title == "Lunar Ledger")
    speak(f"Move Lunar Ledger to the left half of screen {number}", pointer=False)
    left, top, right, bottom = windows._rect(active.hwnd)
    assert abs(left - next(s.work[0] for s in screens if s.number == number)) < 15
    speak("Maximize this window", pointer=False)
    assert tabs.isMaximized()
    speak("Restore this window", pointer=False)
    assert not tabs.isMaximized()
    other = QWidget()
    other_layout = QVBoxLayout(other)
    digest = QCheckBox("Daily digest")
    other_layout.addWidget(digest)
    from PySide6.QtWidgets import QGroupBox
    edits = []
    for section in ("Shipping", "Billing"):
        group = QGroupBox(section)
        group_layout = QVBoxLayout(group)
        edit = QPushButton("Edit")
        edit.clicked.connect(lambda checked=False, s=section: edits.append(s))
        group_layout.addWidget(edit)
        other_layout.addWidget(group)
    other.setWindowTitle("Marble Index")
    other.resize(320, 180)
    other.show()
    other.activateWindow()
    QTest.qWait(300)
    print("Fixture states", [(h.name, h.state, h.method) for h in run(win.elements, desktop.foreground())], flush=True)
    speak("Click Edit under Shipping", "Click sent · Native button")
    QTest.qWait(200)
    assert edits == ["Shipping"]
    speak("Click the Daily digest checkbox")
    assert digest.isChecked()
    speak("Click that again")
    assert not digest.isChecked()
    speak("Turn on Daily digest")
    assert digest.isChecked()
    speak("Turn on Daily digest", "Verified · Already on", pointer=False)
    assert digest.isChecked()
    speak("Minimize Lunar Ledger", pointer=False)
    assert tabs.isMinimized() and not other.isMinimized()
    speak("Restore it", pointer=False)
    assert not tabs.isMinimized()
    other.setWindowTitle("CtrlSpeak 0.16.6 · Aurora Glass")
    speak("Minimize the Control Speak window", pointer=False)
    assert other.isMinimized()
    speak("Restore it", pointer=False)
    assert not other.isMinimized()
    other.activateWindow()
    QTest.qWait(300)
    from PySide6.QtWidgets import QListWidget, QSlider
    results = QListWidget()
    results.addItems(["Blue mountain", "Quiet forest", "Yellow field"])
    results.setAccessibleName("Search results")
    other_layout.addWidget(results)
    slider = QSlider()
    slider.setAccessibleName("Audio level")
    other_layout.addWidget(slider)
    zoom = QPushButton("Zoom in")
    zoom.clicked.connect(lambda: edits.append("zoom"))
    zoom_click = QSignalSpy(zoom.clicked)
    other_layout.addWidget(zoom)
    other.resize(460, 540)
    other.move(app.primaryScreen().availableGeometry().topLeft())
    QTest.qWait(400)
    print("Fixture geometry", win.virtual_screen(), windows._rect(int(other.winId())), flush=True)
    rows = run(win.elements, desktop.foreground())
    print("Expanded UIA", [(h.name, h.role, h.actions, h.parent, h.center) for h in rows], flush=True)
    assert any(h.role == "slider" and "adjust" in h.actions for h in rows)
    clicked = []
    results.itemClicked.connect(lambda item: clicked.append(item.text()))
    speak("Click the second result", "Verified")
    assert results.currentRow() == 1 and clicked == ["Quiet forest"], (results.currentRow(), clicked)
    import json
    def decide(key, body):
        choices = json.loads(body)["questions"]["match"]["criteria"]
        choice = next(k for k, value in choices.items() if "Zoom in" in value)
        return {"usage": {"total_input_tokens": 96}, "answers": {
            "match": {"type": "choice", "confidence": .98, "choice": choice,
                      "probabilities": {k: float(k == choice) for k in choices}},
            "risk": {"type": "noul", "noul": .01}}}
    cmd.set_decision("AIza" + "x"*35, 1, True)
    with patch("utils.command_ai._post", decide):
        speak("Click the button that makes the text bigger", "Click sent")
    # Qt dispatches the UI Automation Invoke action via animateClick. Its
    # clicked signal can follow the native helper's acknowledgement.
    assert "Decision 2" in cmd.history[0]["route"], cmd.history[0]
    if not zoom_click.count():
        assert zoom_click.wait(1200), (edits, cmd.history[0])
    assert edits == ["Shipping", "zoom"] and zoom_click.count() == 1, edits
    print("Decision 2 fixture verified one Zoom in click", flush=True)
    cmd.set_decision("", 1, False)
    # Use a real synthetic protected window. No image or control names are
    # retained. Test read-only geometry separately from the input boundary.
    from utils import screen_vision
    other.setWindowTitle("Password Manager - disposable mask fixture")
    QTest.qWait(100)
    own = next(r for r in windows.inventory(desktop.foreground())[0] if r.target.hwnd == int(other.winId()))
    try:
        win.protect(own.target)
    except win.ProtectedField:
        pass
    else:
        raise AssertionError("The protected window accepted input")
    frame = screen_vision.capture_masked(windows._rect(own.target.hwnd), [own])
    assert frame.getpixel((frame.width // 2, frame.height // 2))[:3] == (18, 22, 30)
    print("Protected Qt window blocked and masked", flush=True)
    other.close()
    QTest.qWait(150)

    started = time.monotonic()
    proc = launch_fixture_browser(root)
    pids.add(proc.pid)
    try:
        active, found = wait_for_fixture_tabs(
            proc, desktop, windows, win, run, QTest.qWait, ctypes.windll.user32)
        print("Browser fixture", active.app, [h.name for h in found], f"ready in {time.monotonic()-started:.2f}s", flush=True)
        for command in ("Look at my browser window and click on the YouTube tab", "Go to Property 24 tab"):
            active = desktop.foreground()
            choices = run(win.locate, active, interpret(command), lambda: True)
            assert len(choices) == 1, choices
            speak(command)
            QTest.qWait(300)
        assert desktop.foreground().app in ("Chrome", "Edge")
        speak("Click the Third button in Lunar Ledger", "Click sent")
        QTest.qWait(200)
        assert desktop.foreground().hwnd == int(tabs.winId()) and counts == [1, 3, 3]
        speak("Move this window to the right side", pointer=False)
        assert windows._rect(int(tabs.winId()))[0] > left
        speak("Scroll down in Lunar Ledger", "Scroll sent")
        # The model sees only the current observation. Find the control by
        # label in that turn, then assert a real browser form handler ran.
        cmd.set_decision("synthetic-task-key-123", 1, False)
        cmd.assistant.tasks = True
        turns = []
        def planner(key, body):
            assert cmd.snapshot()["taskPhase"] == "plan"
            data = json.loads(body)
            assert len(data["contents"][0]["parts"]) == 1
            context = json.loads(data["contents"][0]["parts"][0]["text"])
            screen = context["current_screen"]
            rows = screen["controls"]
            print("Task observation", screen["app"], [(r["role"], r["label"]) for r in rows
                  if r["role"] in ("edit", "tabitem")], flush=True)
            if not turns:
                line = 'open "' + active.app + '"'
            elif len(turns) == 1:
                field = next(r for r in rows if r["role"] == "edit" and r["label"] == "City search")
                line = 'type #' + str(field["id"]) + ' "houses in Pretoria"'
            elif len(turns) == 2:
                line = "press enter"
            else:
                assert any("Results for houses in Pretoria" in r["label"] for r in rows)
                line = 'done "Results for houses in Pretoria"'
            turns.append(line)
            payload = json.dumps(dict(action=line, expect="Search results", review=False))
            return {"usageMetadata": {"promptTokenCount": 200, "totalTokenCount": 250},
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": payload}]}}]}
        with patch("utils.credential_store.gemini_free_confirmed", lambda key: key == "synthetic-task-key-123"), patch(
                "utils.task_gemini._post_generate", lambda key, model, body, **kw: planner(key, body)):
            assert cmd.snapshot()["geminiScope"] == "text"
            speak(f"Open {active.app} and search for houses in Pretoria",
                  f"Gemini Free ({cmd.route_model('gemini_free')}) reports completion")
        assert len(turns) == 4 and cmd.task_detail == "Results for houses in Pretoria", turns
        assert "Pretoria" not in repr(cmd.history)
        assert "check" in seen_stages and not cmd.snapshot()["taskPhase"], seen_stages
        print("Agent Bar phases during the Windows search", sorted(seen_stages), flush=True)
        print("Autonomous Windows browser search confirmed through a fresh result observation", flush=True)
        cmd.set_decision("", 1, False)
        tabs.close()
        verify_window_changes()
        verify_field_handoff(run)
    finally:
        if proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            proc.wait(timeout=10)
        overlay.dispose()
        permission.stop()


if __name__ == "__main__":
    if sys.platform != "win32" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Use an isolated Windows CI runner.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.environ.update(APPDATA=folder, LOCALAPPDATA=folder)
        verify(Path(folder))
