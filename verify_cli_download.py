from unittest.mock import patch
import os, subprocess, tempfile, time, hashlib, sys
from pathlib import Path
assert os.environ.get("GITHUB_ACTIONS")=="true" and sys.platform=="win32"
with tempfile.TemporaryDirectory(prefix="CtrlSpeak real agy ",ignore_cleanup_errors=True) as work:
    os.environ.update(LOCALAPPDATA=work,APPDATA=work,HOME=work,USERPROFILE=work,XDG_CONFIG_HOME=work,
                      CTRLSPEAK_BACKEND="api",CTRLSPEAK_API_URL="http://127.0.0.1:9")
    from PySide6.QtTest import QTest
    from PySide6.QtQuick import QQuickItem
    from PySide6.QtCore import QMetaObject
    from utils import command_planner as planner, config_paths, qt_gui as gui, qt_bridge, antigravity_setup as setup
    config_paths.load_settings()
    gui.ensure_management_ui_thread()
    gui._queue_timer.stop()
    init=qt_bridge.AuroraBridge.__init__
    def isolated(self,*args,**kwargs):
        init(self,*args,**dict(kwargs,start_timer=False))
    with patch.object(qt_bridge.AuroraBridge,"__init__",isolated):
        owner=gui.ManagementWindow()
    try:
        window,bridge=owner.window,owner.bridge
        owner.bring_to_front()
        window.setProperty("currentPage","Commands")
        window.findChild(QQuickItem,"commandsView").setProperty("section",2)
        QTest.qWait(200)
        button=window.findChild(QQuickItem,"setupGoogle")
        assert button.isVisible() and button.isEnabled() and button.property("text")=="Install & sign in"
        assert not planner.executable()
        path=os.environ["PATH"]
        calls=[]
        old_login=planner.login
        def status_only(binary, interactive):
            calls.append(interactive)
            if interactive:
                raise planner.Unavailable("Stop at browser boundary")
            return old_login(binary, False)
        with patch.object(planner,"login",status_only):
            assert QMetaObject.invokeMethod(button,"click")
            deadline=time.monotonic()+250
            last=""
            while bridge.state["googleBusy"] and time.monotonic()<deadline:
                QTest.qWait(100)
                time.sleep(.02)
                status=bridge.state["googleStatus"]
                if status!=last and " MB" not in status:
                    print(status,flush=True)
                    last=status
        assert not bridge.state["googleBusy"] and not bridge.state["googleReady"]
        binary=Path(work)/"agy/bin/agy.exe"
        assert binary.is_file(), bridge.state["googleStatus"]
        assert planner.executable()==bridge.state["cliPath"]==str(binary.resolve())
        assert setup.install(lambda n:None)==str(binary.resolve())
        assert os.environ["PATH"]==path
        with binary.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==setup._SHA256
        print("Verified CLI bytes",binary.stat().st_size,"version",subprocess.check_output([str(binary),"--version"],cwd=work,timeout=15).decode().strip(),flush=True)
        print("Login calls",calls,flush=True)
        assert calls==[False,True]
        print("CLI setup verified with real downloaded binary through login --status. Stopped before Google browser authorization.")
    finally:
        owner.dispose()
