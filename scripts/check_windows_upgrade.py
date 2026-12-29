"""Post-publication smoke check for a disposable Windows runner. Qt drives the signed base version's updater."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

BASE = os.environ["BASE_VERSION"]
REVISION, TRANSFER = {
    "0.15.19": ("a1fa0b002d87deed2660d55fbfa602eb7019aca8", "full"),
    "0.15.35": ("79fe52bf0d49411d7ea3b3ac65a923a650bde8d8", "delta"),
}[BASE]

ROOT = Path(__file__).resolve().parents[1] / "base015"
sys.path.insert(0, str(ROOT))


def stop_disposable(pid, installed):
    if sys.platform == "win32":
        # Only stop the verified temporary test executable, never another client.
        command = ("$p=Get-Process -Id " + str(int(pid)) + " -ErrorAction SilentlyContinue; "
                   "if ($p -and $p.Path -eq $env:TEST_APP) {taskkill /T /F /PID $p.Id}")
        subprocess.run(["powershell", "-NoProfile", "-Command", command],
                       env=dict(os.environ, TEST_APP=str(installed)), check=True, timeout=30)
    elif Path(f"/proc/{pid}/exe").resolve() == installed and os.getpgid(pid) == pid:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(80):
            if not Path(f"/proc/{pid}/exe").exists():
                break
            time.sleep(.1)


def copy_checked_resources(exe):
    # Use the executable just verified by the source version's updater. Check the
    # packaged QML against the tagged files and use its actual native bridge.
    from PyInstaller.archive.readers import CArchiveReader
    archive = CArchiveReader(str(exe))
    names = {key.replace(chr(92), "/"): key for key in archive.toc}
    root = Path(__file__).resolve().parents[1]
    for item in ("AssistantNumbers", "AssistantCursor", "AssistantDock", "CommandPanel",
                 "CommandHighlight", "CommandsPage", "GooglePanel", "AssistantAnnotations", "KeyPhrasesPage"):
        rel = f"ui/aurora/{item}.qml"
        assert archive.extract(names[rel]).replace(b"\r\n", b"\n") == (root/rel).read_bytes().replace(b"\r\n", b"\n"), item
    modules = archive.open_embedded_archive("PYZ.pyz").toc
    agy_code = archive.open_embedded_archive("PYZ.pyz").extract("utils.antigravity_setup")
    download = next(fn for fn in agy_code.co_consts if getattr(fn, "co_name", None) == "_download")
    assert "monotonic" not in download.co_names and "deadline" not in download.co_varnames
    assert "sha256" in download.co_names and "_MAX_BYTES" in download.co_names
    print("Verified the installed Antigravity download has no elapsed-time cutoff and retains integrity checks.",flush=True)
    assert "utils.antigravity_setup" in modules
    assert "utils.command_planner" in modules
    google = archive.extract(names["ui/aurora/GooglePanel.qml"])
    assert b"heliumSaved" in google and b"Disable Helium" in google
    assert b"heliumSaved" in archive.extract(names["ui/aurora/CommandsPage.qml"])
    print("Verified the installed Helium preference controls and reconnect status.",flush=True)
    assert b"card.backend.setupGoogle()" in google and b"Install & sign in" in google
    print("The installed desktop includes the verified GooglePanel with its CLI installer and login modules.",flush=True)
    for old in ("restore_090", "ui_theme", "keyboard_guide_ui", "midnight_overlay", "midnight_signal_ui"):
        assert "utils." + old not in modules, old
    page = "ui/aurora/settings/UpdatesPage.qml"
    qml = archive.extract(names[page])
    assert qml.replace(b"\r\n", b"\n") == (root/page).read_bytes().replace(b"\r\n", b"\n")
    assert b"restore090" not in qml and b"0.9.0" not in qml
    assert all(button in qml for button in (b"checkUpdatesButton", b"downloadUpdateButton", b"installUpdateButton"))
    print("Verified the installed Updates page, upgrade buttons and removal of the manual 0.9.0 downgrade and retired modules",flush=True)
    for name in ("desktop_tasks", "task_model", "task_desktop", "freefall.commands",
                 "freefall.elements", "freefall.draw", "freefall.act.keys",
                 "freefall.open_links", "freefall.tlds", "freefall.observation"):
        assert "utils." + name in modules, name
    for module in ("guide_session", "annotations", "task_evidence", "task_trace",
                   "task_permissions", "screen_privacy", "key_phrases"):
        assert "utils." + module in modules, module
    assert b"dockTaskPhases" in archive.extract(names["ui/aurora/AssistantDock.qml"])
    assert b"Copy timing report" in archive.extract(names["ui/aurora/TaskActivity.qml"])
    native = root / "build" / "ScreenReader.exe"
    native.parent.mkdir(exist_ok=True)
    native.write_bytes(archive.extract(names["tools/assistant/ScreenReader.exe"]))
    rejected = subprocess.run([str(native), "speak-test"], input=b"<speak>test</speak>",
                              capture_output=True, timeout=25, check=False)
    assert rejected.returncode == 5 and not rejected.stdout
    print("Installed native speech bridge rejected markup without playing audio.", flush=True)
    print("Verified the autonomous task modules and nine UI resources and extracted the signed desktop's UIA bridge", flush=True)


def verify(work):
    for name in tuple(os.environ):
        if name.startswith("CTRLSPEAK_") or name in ("OPENAI_API_KEY", "OPENAI_KEY", "DBUS_SESSION_BUS_ADDRESS"):
            del os.environ[name]
    os.environ.update(APPDATA=str(work), XDG_CONFIG_HOME=str(work), XDG_CACHE_HOME=str(work / "cache"),
                      QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", DISPLAY="",
                      CTRLSPEAK_BACKEND="api", CTRLSPEAK_API_URL="http://127.0.0.1:9",
                      CTRLSPEAK_PROVIDER_STRATEGY="whisper-tiny-only")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    from utils import config_paths as config, update_manager as manager, update_helper as helper
    from utils import qt_gui as gui

    assert manager.APP_VERSION == BASE
    assert Path(manager.__file__).resolve().is_relative_to(ROOT)
    import requests
    # Read the immutable public metadata, then use the source version's verifier for all checks.
    url = f"https://github.com/Wouter-Bekker-AI/CtrlSpeak/releases/download/v{BASE}/update-manifest."
    def fetch(ext):
        resp = requests.get(url + ext, timeout=(15, 45))
        resp.raise_for_status()
        return resp.content

    meta, base_asset, version, _ = manager.verify_signed_manifest(fetch("json"), fetch("sig"))
    assert meta["desktop"]["revision"] == REVISION
    assert str(version) == BASE and base_asset.platform == "windows"
    candidate = work / base_asset.name
    with requests.get(base_asset.url, stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        with candidate.open("xb") as stream:
            for part in response.iter_content(1024 * 1024):
                stream.write(part)
                assert stream.tell() <= base_asset.size
    manager.verify_file(candidate, base_asset)
    installed = work / "bin" / helper._stable_executable_name()
    installed.parent.mkdir()
    shutil.copy2(candidate, installed)
    current = manager.sha256_file(installed)
    profile = config.get_config_dir()
    assert profile.resolve().is_relative_to(work)
    prefs = profile / "settings.json"
    prefs.write_text(json.dumps(dict(config.DEFAULT_SETTINGS, mode="client", transcription_backend="api",
        api_url="http://127.0.0.1:9", show_whats_new_on_update=False, reduced_motion=True,
        assistant_auto_enable=False, key_phrases_enabled=False, audio_cue_volume=17)))
    marker = profile / "models/fixture.txt"
    marker.write_text("retained")
    config.load_settings()
    gui.ensure_management_ui_thread()
    owner = gui.ManagementWindow(icon=None, offline=True)
    window, bridge = owner.window, owner.bridge
    bridge._timer.stop()
    bridge.requestAction.disconnect(owner._handle_action)
    requests = []
    bridge.requestAction.connect(requests.append)
    helpers = []
    # The initiating process is the source-side Qt harness. Substitute only
    # its packaged path, process lifetime and the user's confirmation choices.
    handoff = helper.prepare_update_handoff

    def launch(args, **kwargs):
        assert args[1] == "--apply-update"
        assert manager.sha256_file(Path(args[0])) == current
        helpers.append(subprocess.Popen(args, **kwargs))
        return helpers[-1]

    def prepare(transaction, **kwargs):
        assert not kwargs
        return handoff(transaction, original_pid=-1, launch_process=launch, **kwargs)

    def wait_for(condition, timeout=15):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            QTest.qWait(30)
            time.sleep(.01)
            assert bridge.state["updateState"] != "failed", bridge.state["updateStatus"]
        assert condition(), (requests, bridge.state["updateStatus"])

    def click(name):
        from PySide6.QtCore import QObject
        QTest.qWait(180)
        button = window.findChild(QObject, name)
        assert button and button.isVisible() and button.isEnabled(), name
        point = button.mapToScene(QPointF(button.width()/2, button.height()/2)).toPoint()
        assert 0 < point.y() < window.height(), (name, point)
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        QTest.qWait(110)

    transaction = None
    try:
        window.resize(1000, 720)
        window.setProperty("currentPage", "Updates")
        with patch.object(bridge, "_offline", False), patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "_MEIPASS", str(ROOT), create=True), patch.object(sys, "executable", str(installed)), patch.object(helper, "prepare_update_handoff", prepare):
            bridge._update_runtime = manager.classify_runtime()
            bridge._apply_update(bridge._coordinator.snapshot())
            click("checkUpdatesButton")
            wait_for(lambda: bridge.state['updateState'] not in ['idle','checking'], 90)
            print('Check for updates:',bridge.state['updateState'],bridge.state['updateStatus'],flush=True)
            assert bridge.state["updateCanDownload"] and bridge.state["updateVersion"]=="0.15.36"
            release = bridge._coordinator.release
            assert json.loads(release.manifest_bytes)['desktop']['revision']=="4dea0065be65e4ddf58b720a7ac385d0638f6284"
            click('downloadUpdateButton')
            assert requests.pop() == 'confirm:downloadUpdate'
            bridge.confirmAction('downloadUpdate')
            wait_for(lambda: bridge.state['updateCanInstall'], 330)
            transaction = bridge._coordinator.transaction
            row = manager.read_transaction_journal(transaction)
            print('Signed verified update ready:',row['version'],row['transfer_mode'],row['transfer_bytes'],flush=True)
            assert manager.sha256_file(installed) == current
            click("installUpdateButton")
            assert requests.pop() == "confirm:installUpdate"
            print(bridge.state["confirmationTitle"],flush=True)
            bridge.confirmAction("installUpdate")
            wait_for(lambda: "updateShutdown" in requests, 50)
        assert helpers[0].wait(timeout=170) == 0
        row = manager.read_transaction_journal(transaction)
        assert row["state"] == "installed" and row["health_confirmed"] and row["operation"] == "update"
        assert json.loads(transaction.health_response_path.read_text())["version"] == "0.15.36"
        manager.verify_file(installed, release.asset)
        assert manager.sha256_file(Path(row["backup_path"])) == current
        assert json.loads(prefs.read_text())["audio_cue_volume"] == 17 and marker.read_text() == "retained"
        assert row["transfer_mode"] == TRANSFER, row["transfer_mode"]
        assert json.loads(prefs.read_text())["assistant_auto_enable"] is False
        assert json.loads(prefs.read_text())["key_phrases_enabled"] is False
        copy_checked_resources(installed)
        receipt = dict(base=BASE,revision="4dea0065be65e4ddf58b720a7ac385d0638f6284",status="verified", platform=sys.platform, transfer=row["transfer_mode"],bytes=row["transfer_bytes"], sha256=release.asset.sha256, version=row["version"], backup=current,health=True,settings=True,model_marker=True,actions=["checkUpdatesButton","downloadUpdateButton","installUpdateButton"])
        (Path(__file__).parent/"qt-receipt.json").write_text(json.dumps(receipt,indent=2))
        print(receipt,flush=True)
    finally:
        owner.dispose()
        if transaction:
            pid = manager.read_transaction_journal(transaction).get("new_pid")
            if pid:
                stop_disposable(pid, installed)
        logging.shutdown()


if __name__ == "__main__":
    assert os.environ.get("GITHUB_ACTIONS") == "true" and sys.platform == "win32"
    with tempfile.TemporaryDirectory(prefix="ctrlspeak-ui-upgrade-",ignore_cleanup_errors=True) as folder:
        verify(Path(folder).resolve())
