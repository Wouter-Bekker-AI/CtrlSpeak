"""Exercise the CI fixture handshake without borrowing the user's foreground browser."""
from types import SimpleNamespace as Obj

import pytest

from scripts.verify_screen_windows import wait_for_fixture_tabs


pytestmark = pytest.mark.core_headless


def test_fixture_focus_is_limited_to_the_launched_pid():
    rights, activated, scanned = [], [], []
    proc = Obj(pid=20, poll=lambda: None)
    browser = Obj(hwnd=22, pid=20, app="Chrome")
    windows = Obj(inventory=lambda active: ([Obj(target=browser, minimized=False)], []),
                  _force_foreground=lambda user32, hwnd: activated.append(hwnd.value))
    unrelated = Obj(pid=19, app="Chrome")
    desktop = Obj(foreground=lambda: browser if activated else unrelated)
    user = Obj(AllowSetForegroundWindow=rights.append)

    def tabs(window, only_tabs):
        scanned.append((window, only_tabs))
        if len(scanned) == 1:
            return [Obj(name="fixture0.html"), Obj(name="fixture1.html")]
        return [Obj(name="Research notes - YouTube"), Obj(name="Property24 - City map")]

    active, found = wait_for_fixture_tabs(proc, desktop, windows, Obj(elements=tabs),
                                          lambda fn, *a: fn(*a), lambda ms: None, user)
    assert active == browser and len(found) == 2
    assert rights == [20] and activated == [22]
    assert scanned == [(browser, True), (browser, True)]


def test_fixture_requires_distinct_tabs_and_reports_progress():
    browser = Obj(pid=20, app="Chrome")
    win = Obj(elements=lambda *_: [Obj(name="Research notes - YouTube Property24 - City map"), Obj(name="Extra")])
    waits = []
    with pytest.raises(AssertionError, match="Expected two loaded local browser tabs.*loaded"):
        wait_for_fixture_tabs(Obj(pid=20, poll=lambda: None), Obj(foreground=lambda: browser),
                              None, win, lambda f, *a: f(*a), waits.append, Obj(AllowSetForegroundWindow=lambda pid: None))
    assert waits == [200] * 75


def test_launch_real_browser_with_isolated_software_rendering_profile(monkeypatch, tmp_path):
    from scripts import verify_screen_windows as fixture
    program = tmp_path / "Google/Chrome/Application/chrome.exe"
    program.parent.mkdir(parents=True)
    program.touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(fixture.subprocess, "Popen", lambda args: args)
    args = fixture.launch_fixture_browser(tmp_path)
    assert args[0] == str(program)
    assert "--user-data-dir=" + str(tmp_path / "browser-data") in args
    assert all(arg in args for arg in ("--disable-gpu", "--force-renderer-accessibility", "--new-window"))
    assert not any(arg.startswith(("--headless", "--no-sandbox", "--remote-debugging")) for arg in args)
    assert args[-2:] == [(tmp_path / f"fixture{i}.html").as_uri() for i in range(2)]
    assert "City search" in (tmp_path / "fixture0.html").read_text()
