import os,sys,subprocess,uuid
from pathlib import Path
assert sys.platform=="win32" and os.environ.get("GITHUB_ACTIONS")=="true"
root=Path(__file__).resolve().parents[1]
server=root/"server/whisper_transcription"
sys.path[:0]=[str(root),str(server),str(server/"tests")]
"""Offline recording, real CtrlSpeak gateway routing, synthetic providers, no network."""
from test_v06_routing import FakeBackend,FakeProvider,ProviderFailure,ProviderRouter,CorrectionStore,create_app,TestClient
from types import SimpleNamespace as Obj
import tempfile,threading,wave,json
from pathlib import Path
from unittest.mock import patch
from utils import transcription_backend as b, voice_commands, command_desktop
from utils.screen_targets import Hit
from utils.dictation_integration import DesktopDictationController

def exercise(root,handsfree):
    gpu=FakeProvider("ubuntu-gpu-large-v3-turbo",ProviderFailure("offline",category="worker_unavailable",retryable=True))
    cloud=FakeProvider("openai-gpt-transcribe",dict(raw_text="click Calendar",language="en",detected_language="en",detected_languages=["en"],segments=[]))
    tiny=FakeProvider("nova-tiny-whisper",{})
    strategy="ubuntu-gpu-preferred"
    router=ProviderRouter([gpu,cloud,tiny],{strategy:(gpu.id,cloud.id,tiny.id)},default_strategy=strategy)
    app=create_app(store=CorrectionStore(root/"gateway.sqlite3"),backend=FakeBackend(),router=router,temp_dir=root/"uploads",service_role="gateway",clients_json='{"tester":{"token":"fixture-bearer"}}',environ={})
    assert b.get_session_openai_api_key()=="only-a-test" and b.get_runtime_backend_config().provider_strategy==strategy
    clock=[100.]
    ready=threading.Event()
    target=command_desktop.Target(101,50,107,"Test")
    hit=Hit(target,"button","Calendar",(2,4,8,8),"7")
    delivered=[]
    posts=[]
    def record(path,stop,endpoint):
        assert ready.wait(3)
        if handsfree:
            for block in [b"\0\0"*1024]*12+[b"\x00\x20"*1024]*16+[b"\0\0"*1024]*27:
                pcm=endpoint(block)
                if pcm: break
            assert pcm
        else:
            assert stop.is_set()
            pcm=b"\x00\x10"*4096
        with wave.open(str(path),"wb") as f:
            f.setparams((1,2,44100,0,"NONE","NONE"))
            f.writeframes(pcm)
    host=Obj(settings={},client_enabled=True,RATE=44100,record_audio=record,
             _set_pyaudio_capture_pending=lambda v:None,_transcription_state_lock=threading.RLock(),
             is_transcription_busy=lambda:False,create_recording_file_path=lambda:root/"speech.wav",
             cleanup_recording_file=lambda p:p.unlink(missing_ok=True))
    ctrl=host.commands=voice_commands.Commands(host,Obj(foreground=lambda:target),clock=lambda:clock[0])
    owner=DesktopDictationController(host)
    owner.mouse_ready=True
    owner.mouse=Obj(is_alive=lambda:True)
    ctrl.configure(True,True,True,"f8")
    ctrl.assistant.enabled=True
    with TestClient(app,client=("10.83.233.3",50000)) as local:
        def post(url,path,**kwargs):
            assert url=="https://offline.invalid/v1/transcribe" and kwargs['fields']=={"strategy":strategy}
            r=local.post("/v1/transcribe",headers=kwargs['headers'],data=kwargs['fields'],files={"audio":(kwargs["filename"],path.read_bytes(),kwargs["content_type"])})
            result=r.json()
            posts.append(dict(status=r.status_code,provider=result.get("provider_used"),attempts=[a["status"] for a in result.get("attempts",[])],audio=kwargs["content_type"]))
            return r.status_code,result,{}
        def dispatch(item,valid,arrived):
            assert valid() and item==hit
            arrived(item.center)
            delivered.append(item.identity)
            return "Click sent"
        def locate(target,query,valid):
            assert query.description=="calendar" and valid()
            return [hit]
        with patch.object(b,"post_audio",post),patch("utils.screen_windows.locate",locate),patch("utils.screen_windows.dispatch",dispatch):
            assert owner.command_edge("f8",True)
            clock[0]+=.09 if handsfree else .5
            assert owner.command_edge("f8",False)
            ready.set()
            ctrl.worker.join(20)
            print(handsfree,posts,delivered,ctrl.message)
            assert len(posts)==1 and posts[0]["attempts"]==["failed","succeeded"] and posts[0]["provider"]==cloud.id
            assert len(gpu.calls)==len(cloud.calls)==1 and not tiny.calls and cloud.calls[0].openai_api_key=="only-a-test"
            assert delivered==["7"] and ctrl.history[0]["route"]=="OpenAI · Windows" and not (root/"speech.wav").exists()
            assert "only-a-test" not in repr(ctrl.snapshot())
            ctrl.cancel()
            return dict(mode="handsfree" if handsfree else "hold",**posts[0],dispatches=len(delivered),route=ctrl.history[0]["route"])

from utils import credential_store as store

def check(phase):
    from utils import config_paths
    config_paths.load_settings()
    if phase=="save":
        from PySide6.QtQuick import QQuickItem
        from PySide6.QtTest import QTest
        from PySide6.QtCore import QMetaObject
        from utils import qt_gui as gui, qt_bridge
        b.save_backend_config(backend="api",api_url="https://offline.invalid",api_token="fixture-bearer",
                              feedback_capture_method="disabled",provider_strategy="ubuntu-gpu-preferred",
                              allowed_output_languages=())
        gui.ensure_management_ui_thread()
        gui._queue_timer.stop()
        init=qt_bridge.AuroraBridge.__init__
        def offline_devices(self,*args,**kwargs):
            init(self,*args,**dict(kwargs,start_timer=False))
        with patch.object(qt_bridge.AuroraBridge,"__init__",offline_devices):
            owner=gui.ManagementWindow()
        try:
            owner.bring_to_front()
            owner.window.setProperty("currentPage","System")
            QTest.qWait(300)
            field=owner.window.findChild(QQuickItem,"openaiKeyField")
            assert field and field.isVisible()
            toggle=next(item for item in owner.window.findChildren(QQuickItem)
                        if item.isVisible() and item.property("text")=="Remember securely on this computer" and item.property("checked") is not None)
            if not toggle.property("checked"):
                assert QMetaObject.invokeMethod(toggle, "click")
            assert toggle.property("checked")
            field.setProperty("text","only-a-test")
            save=owner.window.findChild(QQuickItem,"saveConnectionButton")
            assert save and save.isEnabled() and QMetaObject.invokeMethod(save,"click")
            QTest.qWait(240)
            assert not field.property("text")
            assert store.load_openai_api_key()=="only-a-test"
            assert "only-a-test" not in repr(owner.bridge.state)
            assert "only-a-test" not in config_paths.get_config_file_path().read_text(encoding="utf8")
            print("System Save connection persisted a synthetic key only in the Windows test vault.",flush=True)
        finally:
            owner.dispose()
    elif phase=="restart":
        assert not b.get_session_openai_api_key()
        b.activate_runtime_backend_config()
        assert b.initialize_openai_api_key_from_secure_storage()
        print("Fresh process restored the test credential and active route.",flush=True)
        for tap in (False,True):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                result=exercise(Path(tmp),tap)
                print(result,flush=True)
        b.forget_openai_api_key()
    else:
        assert not b.initialize_openai_api_key_from_secure_storage()
        print("Second restart verified forgetting the synthetic credential.",flush=True)

if __name__=="__main__":
    if len(sys.argv)>1:
        store.OPENAI_CREDENTIAL_TARGET="CtrlSpeak/Tests/"+str(uuid.UUID(sys.argv[2]))
        check(sys.argv[1])
    else:
        target=str(uuid.uuid4())
        store.OPENAI_CREDENTIAL_TARGET="CtrlSpeak/Tests/"+target
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                env=dict(os.environ,APPDATA=folder,LOCALAPPDATA=folder,XDG_CONFIG_HOME=folder)
                for step in ("save","restart","forgotten"):
                    subprocess.run([sys.executable,__file__,step,target],env=env,check=True,timeout=55)
        finally:
            store.delete_openai_api_key()
