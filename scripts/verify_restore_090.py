"""Exercise the Aurora rollback button and real frozen helper in an isolated test profile."""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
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


def verify(work, candidate, base):
    for name in tuple(os.environ):
        if name.startswith("CTRLSPEAK_") or name in ("OPENAI_API_KEY", "OPENAI_KEY", "DBUS_SESSION_BUS_ADDRESS"):
            del os.environ[name]
    os.environ.update(APPDATA=str(work), XDG_CONFIG_HOME=str(work), XDG_CACHE_HOME=str(work / "cache"),
                      QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software", DISPLAY="",
                      CTRLSPEAK_BACKEND="api", CTRLSPEAK_API_URL="http://127.0.0.1:9",
                      CTRLSPEAK_PROVIDER_STRATEGY="whisper-tiny-only")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    from utils import config_paths as config, update_manager as manager, update_helper as helper, restore_090
    from utils import qt_gui as gui

    release = restore_090.release()
    installed = work / "bin" / helper._stable_executable_name()
    installed.parent.mkdir()
    shutil.copy2(candidate, installed)
    current = manager.sha256_file(installed)
    profile = config.get_config_dir()
    assert profile.resolve().is_relative_to(work)
    prefs = profile / "settings.json"
    prefs.write_text(json.dumps(dict(config.DEFAULT_SETTINGS, mode="client", transcription_backend="api",
        api_url="http://127.0.0.1:9", show_whats_new_on_update=False, reduced_motion=True, audio_cue_volume=17)))
    marker = profile / "models/fixture.txt"
    marker.write_text("retained")
    if base:
        manager.verify_file(base, release.asset)
        # Exercise the retained 0.9.0 backup from the upgrade before 0.15.1.
        directory = manager.get_updates_dir() / ("a" * 32)
        directory.mkdir()
        (directory / "transaction.json").write_text(json.dumps(dict(transaction_id=directory.name,
            product="ctrlspeak", state="installed", health_confirmed=True, operation="update",
            source_version="0.9.0", version="0.15.0", installation_path=str(installed))))
        shutil.copy2(base, directory / "previous-executable")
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
        assert args[1] == "--restore-090"
        assert manager.sha256_file(Path(args[0])) == current
        helpers.append(subprocess.Popen(args, **kwargs))
        return helpers[-1]

    def prepare(transaction, **kwargs):
        assert kwargs == {"restoring": True}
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
                patch.object(sys, "executable", str(installed)), patch.object(helper, "prepare_update_handoff", prepare):
            bridge._update_runtime = manager.classify_runtime()
            bridge._apply_update(bridge._coordinator.snapshot())
            click("restore090Button")
            assert requests.pop() == "confirm:restore090"
            bridge.cancelConfirmation()
            assert bridge._coordinator.transaction is None
            click("restore090Button")
            assert requests.pop() == "confirm:restore090"
            bridge.confirmAction("restore090")
            wait_for(lambda: bridge.state["updateCanInstall"], 180)
            transaction = bridge._coordinator.transaction
            row = manager.read_transaction_journal(transaction)
            assert row["transfer_mode"] == ("backup" if base else "full"), row["transfer_mode"]
            assert manager.sha256_file(installed) == current
            click("installUpdateButton")
            assert requests.pop() == "confirm:installUpdate"
            assert "0.9.0" in bridge.state["confirmationTitle"]
            bridge.confirmAction("installUpdate")
            wait_for(lambda: "updateShutdown" in requests, 50)
        assert helpers[0].wait(timeout=170) == 0
        row = manager.read_transaction_journal(transaction)
        assert row["state"] == "installed" and row["health_confirmed"] and row["operation"] == "restore_090"
        assert json.loads(transaction.health_response_path.read_text())["version"] == "0.9.0"
        manager.verify_file(installed, release.asset)
        assert manager.sha256_file(Path(row["backup_path"])) == current
        assert json.loads(prefs.read_text())["audio_cue_volume"] == 17 and marker.read_text() == "retained"
        print("Rollback verified via Qt, detached helper and signed 0.9.0 startup",
              sys.platform, row["transfer_mode"], release.asset.sha256, flush=True)
    finally:
        owner.dispose()
        if transaction:
            pid = manager.read_transaction_journal(transaction).get("new_pid")
            if pid:
                stop_disposable(pid, installed)
        logging.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true" and (os.name == "nt" or not args.base):
        raise SystemExit("Use the disposable CI runner or provide a signed Linux base in a clean Linux sandbox.")
    with tempfile.TemporaryDirectory(prefix="ctrlspeak-restore-", ignore_cleanup_errors=True) as folder:
        verify(Path(folder).resolve(), args.candidate.resolve(strict=True), args.base)
