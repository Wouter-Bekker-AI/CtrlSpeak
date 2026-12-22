"""Exercise the real download and login logic with a local response and no account."""
from types import SimpleNamespace
import hashlib
import os
import time

import pytest
import requests

from utils import antigravity_setup as setup, command_planner as planner

pytestmark = pytest.mark.core_headless


@pytest.fixture
def install(tmp_path, monkeypatch):
    win = SimpleNamespace(platform="win32")
    monkeypatch.setattr(setup, "sys", win)
    monkeypatch.setattr(planner, "sys", win)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local Data"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    target = planner.windows_cli_path()
    data = b"test executable"
    monkeypatch.setattr(setup, "_SHA256", hashlib.sha256(data).hexdigest())
    response = requests.Response()
    response.status_code = 200
    response._content = data
    response._content_consumed = True
    def get(url, **kw):
        assert url.startswith("https://storage.googleapis.com/antigravity-public/antigravity-cli/")
        assert kw["stream"] and not kw["allow_redirects"] and kw["timeout"]
        return response
    monkeypatch.setattr(setup.requests, "get", get)
    return target, response


def test_verified_download_without_path_edit_or_overwrite(install, monkeypatch):
    target, response = install
    path = os.environ["PATH"]
    progress = []
    assert setup.install(progress.append) == str(target.resolve())
    assert target.read_bytes() == response.content
    assert progress == [len(response.content)]
    target.chmod(0o755)
    monkeypatch.setattr(setup, "_download", lambda *_: pytest.fail("unexpected reinstallation"))
    assert setup.install(progress.append) == planner.executable() == str(target.resolve())
    assert os.environ["PATH"] == path


def test_progressing_download_can_run_longer_than_five_minutes(install, monkeypatch):
    target, response = install
    elapsed = 0
    progress = []

    def slow_transfer(chunk_size):
        nonlocal elapsed
        for block in response.content:
            elapsed += 25  # Continuous progress with no 30-second idle interval.
            yield bytes([block])

    monkeypatch.setattr(response, "iter_content", slow_transfer)
    with monkeypatch.context() as clock:
        clock.setattr(time, "monotonic", lambda: elapsed)
        setup.install(progress.append)
    assert elapsed > 300
    assert progress[-1] == len(response.content)
    assert target.read_bytes() == response.content


@pytest.mark.parametrize("fault", ["checksum", "redirect", "oversize", "network"])
def test_failure_leaves_no_executable_or_partial_files(install, monkeypatch, fault):
    target, response = install
    if fault == "checksum":
        response._content = b"wrong file"
    elif fault == "redirect":
        response.status_code = 302
    elif fault == "oversize":
        monkeypatch.setattr(setup, "_MAX_BYTES", 2)
    else:
        def broken(*args, **kwargs):
            raise requests.Timeout("private HTTP details")
        monkeypatch.setattr(setup.requests, "get", broken)
    with pytest.raises(setup.SetupError) as exc:
        setup.install(lambda _: None)
    assert "private" not in str(exc.value)
    assert not list(target.parent.iterdir())


def test_setup_does_not_open_browser_on_timeout(monkeypatch):
    calls = []
    def login(path, interactive):
        calls.append(interactive)
        raise planner.Unavailable("Timed out")
    monkeypatch.setattr(planner, "login", login)
    with pytest.raises(planner.Unavailable):
        setup.connect("agy", setup=True, interactive=False, report=lambda _: None)
    assert calls == [False]
