"""Windows CI only. Exercise the Google panel across fresh Qt processes."""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
KEY = "synthetic-ctrlspeak-test-only"
FAKE = """using System;
using System.IO;
class Fake {
    static int Main(string[] args) {
        string marker = Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"), "test-login");
        if (args.Length == 2 && args[0] == "login" && args[1] == "--status")
            return File.Exists(marker) ? 0 : 1;
        if (args.Length == 1 && args[0] == "login" && !File.Exists(marker)) {
            File.WriteAllText(marker, "test-only");
            return 0;
        }
        return 2;
    }
}
"""


def verify(step, profile, store):
    from PySide6.QtCore import QMetaObject, qInstallMessageHandler
    from PySide6.QtQuick import QQuickItem
    from PySide6.QtTest import QTest
    from utils import config_paths, qt_gui as gui, qt_bridge

    qInstallMessageHandler(lambda kind, context, msg: print(msg, file=sys.stderr, flush=True))
    config_paths.load_settings()
    gui.ensure_management_ui_thread()
    gui._queue_timer.stop()
    binary = profile / "agy/bin/agy.exe"
    # No installed CLI on PATH, even in a fresh process with >2047 characters.
    # Qt also uses PATH for its plugin DLLs, so retain the stock runtime.
    extras = [str(profile / ("empty" + str(n))) for n in range(45)]
    long_path = os.pathsep.join([os.environ["PATH"], *extras])
    assert len(long_path) > 2047 and shutil.which("agy.exe", path=long_path) is None
    os.environ["PATH"] = long_path
    initialize = qt_bridge.AuroraBridge.__init__

    def no_devices(self, *args, **kwargs):
        initialize(self, *args, **dict(kwargs, start_timer=False))

    with patch.object(qt_bridge.AuroraBridge, "__init__", no_devices):
        owner = gui.ManagementWindow()
    window, bridge = owner.window, owner.bridge

    def wait_for_login(*, helium=False):
        # Let the Python worker run between Qt events, including both CLI
        # status checks and the simulated browser handoff on first install.
        deadline = time.monotonic() + 14
        while bridge.state["googleBusy"] and time.monotonic() < deadline:
            QTest.qWait(30)
            time.sleep(.02)
        assert not bridge.state["googleBusy"], bridge.state["googleStatus"]
        assert bridge.state["googleReady"], bridge.state["googleStatus"]
        assert bridge.state["commands"]["helium"] is helium, bridge.state["googleStatus"]

    def field(name):
        item = window.findChild(QQuickItem, name)
        assert item is not None, name
        return item

    def click(name):
        item = field(name)
        assert item.isVisible() and item.isEnabled(), name
        assert QMetaObject.invokeMethod(item, "click"), name
        QTest.qWait(80)

    try:
        owner.bring_to_front()
        window.setProperty("currentPage", "Commands")
        field("commandsView").setProperty("section", 2)
        QTest.qWait(200)
        assert not bridge.state["commands"]["enabled"]
        assert not bridge.state["commands"]["ai"]["connected"]
        assert not bridge.state["decisionVaultError"], bridge.state["decisionStatus"]
        assert bridge.state["decisionSaved"] == (step == "restore")
        assert bridge.state["heliumSaved"] == (step == "restore")
        assert not bridge.state["commands"]["helium"] and not bridge.state["googleBusy"]
        assert field("decisionKey").property("text") == ""
        if step == "save":
            from utils import antigravity_setup as setup
            from requests import Response
            assert not bridge.state["cliPath"]
            assert field("setupGoogle").property("text") == "Install & sign in"
            response = Response()
            response.status_code = 200
            response._content = (profile / "fixture.exe").read_bytes()
            response._content_consumed = True
            with patch.object(setup, "_SHA256", hashlib.sha256(response.content).hexdigest()), \
                 patch.object(setup.requests, "get", return_value=response) as download:
                click("setupGoogle")
                wait_for_login()
                download.assert_called_once()
            assert binary.read_bytes() == response.content
            assert (profile / "test-login").is_file()
            print("Install & sign in passed with a fixture download and simulated browser approval", flush=True)
            assert not bridge.state["commands"]["enabled"]
            assert field("enableHelium").property("text") == "Save Helium"
            click("enableHelium")
            assert bridge.state["heliumSaved"] and not bridge.state["commands"]["helium"]
            assert not bridge.state["commands"]["enabled"]
            click("enableHelium")
            assert not bridge.state["heliumSaved"]
            print("Signed-in Helium saved and disabled without starting Commands", flush=True)
        elif step == "restore":
            assert field("enableHelium").property("text") == "Disable Helium"
            assert not bridge.state["googleReady"]
        assert bridge.state["cliPath"] == str(binary.resolve())
        click("startAssistant")
        assert bridge.state["commands"]["assistant"] and not bridge.state["commands"]["vision"]
        if step == "restore":
            wait_for_login(helium=True)
            assert not bridge.state["commands"]["tasks"] and not bridge.state["commands"]["handsFree"]
            assert field("heliumStatus").property("text") == "SAVED · ON"
            print("Start assistant restored Helium in a fresh process without setup or browser login", flush=True)
        click("startAssistant")
        assert not bridge.state["commands"]["enabled"]
        click("toggleCommands")
        if step == "save":
            assert field("rememberDecision").property("checked")
            field("decisionKey").setProperty("text", KEY)
            field("decisionCap").setProperty("currentIndex", 1)
            click("shareLabels")
            click("enableDecision")
            assert field("decisionKey").property("text") == ""
            assert bridge.state["decisionSaved"], bridge.state["decisionStatus"]
            assert bridge.state["commands"]["ai"]["share"]
            assert store.load_decision() == (KEY, 5)
            field("decisionCap").setProperty("currentIndex", 2)
            click("enableDecision")
            assert store.load_decision() == (KEY, 10)
            click("enableHelium")
            assert bridge.state["commands"]["helium"] and bridge.state["heliumSaved"]
            assert config_paths.settings["helium_cli_path"] == str(binary.resolve())
        elif step == "restore":
            wait_for_login(helium=True)
            print("Commands restored Helium after stopping and restarting Assistant", flush=True)
            backend = store._get_backend()
            ptr = ctypes.POINTER(store._CREDENTIALW)()
            assert backend._cred_read(store.DECISION_CREDENTIAL_TARGET, 1, 0, ctypes.byref(ptr))
            try:
                assert ptr.contents.Persist == 2  # CRED_PERSIST_LOCAL_MACHINE
            finally:
                backend._cred_free(ptr)
            ai = bridge.state["commands"]["ai"]
            assert ai["connected"] and ai["cap"] == 10 and not ai["share"]
            assert field("decisionCap").property("currentIndex") == 2
            assert not field("shareLabels").property("checked")
            assert bridge.state["commands"]["helium"]
            assert not bridge.state["commands"]["actions"] and not bridge.state["commands"]["read"]
            assert bridge.system.commands.decision._key == KEY
            click("checkGoogle")
            wait_for_login(helium=True)
            binary.rename(binary.with_suffix(".disabled"))
            click("rescanGoogle")
            assert not bridge.state["googleReady"] and not bridge.state["commands"]["helium"]
            binary.with_suffix(".disabled").rename(binary)
            click("rescanGoogle")
            assert bridge.state["cliPath"] == str(binary.resolve())
            click("toggleCommands")
            assert bridge.state["heliumSaved"]
            click("enableHelium")
            assert not bridge.state["heliumSaved"] and not config_paths.settings["helium_cli_path"]
            click("forgetDecision")
        else:
            assert not bridge.state["commands"]["helium"] and not bridge.state["googleBusy"]
            assert not bridge.state["commands"]["ai"]["connected"]
            print("Disable Helium remained off in another fresh process", flush=True)
            assert store.load_decision() is None
        assert os.environ["PATH"] == long_path
        assert KEY not in repr(bridge.state)
        settings = config_paths.get_config_file_path()
        if settings.exists():
            assert KEY not in settings.read_text("utf-8")
        print("Google panel passed", step, flush=True)
    finally:
        owner.dispose()


def main():
    if sys.platform != "win32" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("Use the isolated Windows CI runner.")
    from utils import credential_store as store

    token = str(uuid.UUID(sys.argv[2])) if len(sys.argv) > 1 else str(uuid.uuid4())
    store.DECISION_CREDENTIAL_TARGET = "CtrlSpeak/Tests/" + token
    store.GEMINI_PLAN_TARGET = store.DECISION_CREDENTIAL_TARGET + "/ConfirmedProject"
    store.AGENT_CREDENTIAL_TARGETS = {
        rid: store.DECISION_CREDENTIAL_TARGET + "/" + rid for rid in store.AGENT_CREDENTIAL_TARGETS
    }
    if len(sys.argv) > 1:
        step = sys.argv[1]
        # Use a separate synthetic project so the legacy Google panel tests
        # below still exercise an unconfirmed Decision 2 key.
        free_key = KEY + "-free-project"
        if step == "save":
            assert not store.gemini_free_confirmed(free_key)
            store.set_gemini_free_confirmation(free_key, True)
        elif step == "restore":
            assert store.gemini_free_confirmed(free_key) and not store.gemini_free_confirmed(KEY)
            store.set_gemini_free_confirmation(free_key, False)
            print("Free Tier confirmation restored for the matching key only", flush=True)
        else:
            assert not store.gemini_free_confirmed(free_key)
        verify(step, Path(os.environ["LOCALAPPDATA"]), store)
        return
    with tempfile.TemporaryDirectory(prefix="CtrlSpeak Google ") as folder:
        root = Path(folder)
        binary = root / "fixture.exe"
        source = root / "status.cs"
        source.write_text(FAKE)
        compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        subprocess.run([str(compiler), "/nologo", "/out:" + str(binary), str(source)], check=True)
        env = dict(os.environ, LOCALAPPDATA=folder, APPDATA=folder, XDG_CONFIG_HOME=folder,
                   CTRLSPEAK_BACKEND="api", CTRLSPEAK_API_URL="http://127.0.0.1:9")
        try:
            for step in ("save", "restore", "forgotten"):
                subprocess.run([sys.executable, __file__, step, token], env=env, check=True, timeout=35)
        finally:
            store.delete_decision()
            store.set_gemini_free_confirmation("", False)


if __name__ == "__main__":
    main()
