"""Exercise a disposable frozen Windows installation through its native UI on GitHub-hosted runners."""
import ctypes as c
from ctypes import wintypes as w
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import psutil
import requests
from PyInstaller.archive.readers import CArchiveReader

env = os.environ
if not (sys.platform == 'win32' and env.get('GITHUB_ACTIONS') == 'true'
        and env.get('RUNNER_ENVIRONMENT') == 'github-hosted'
        and env.get("GITHUB_REPOSITORY") == "Wouter-Bekker-AI/CtrlSpeak"):
    raise SystemExit('Only for a fresh project GitHub-hosted Windows runner')
assert all(p.info['name'] != 'CtrlSpeak.exe' for p in psutil.process_iter(['name']))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
work = Path(tempfile.mkdtemp(prefix="CtrlSpeak-shipping-", dir=env['RUNNER_TEMP'])).resolve()
for key in list(env):
    if key.startswith(('CTRLSPEAK_', 'QT_')) or key in ('OPENAI_API_KEY','OPENAI_KEY','GEMINI_API_KEY'):
        del env[key]
env.update(APPDATA=str(work), QT_QUICK_BACKEND='software', QT_ACCESSIBILITY='1',
           CTRLSPEAK_BACKEND="api", CTRLSPEAK_API_URL="http://127.0.0.1:9",
           CTRLSPEAK_PROVIDER_STRATEGY="whisper-tiny-only")
from utils import config_paths, update_manager as updates

source = env['SOURCE_VERSION']
target = env['EXPECT_VERSION']
u = c.windll.user32
u.SetProcessDpiAwarenessContext(c.c_void_p(-4))
u.WindowFromPoint.argtypes = [w.POINT]
u.WindowFromPoint.restype = w.HWND
u.GetAncestor.argtypes = [w.HWND, w.UINT]
u.GetAncestor.restype = w.HWND
u.GetWindowThreadProcessId.argtypes = [w.HWND,c.POINTER(w.DWORD)]
u.GetWindowTextW.argtypes = [w.HWND, w.LPWSTR, c.c_int]
u.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, c.c_int]
u.IsWindowVisible.argtypes = [w.HWND]
u.PostMessageW.argtypes = [w.HWND,w.UINT,w.WPARAM,w.LPARAM]

def signed(version, revision):
    prefix = 'https://github.com/Wouter-Bekker-AI/CtrlSpeak/releases/download/v' + version + '/update-manifest.'
    def read(ext):
        r = requests.get(prefix + ext, timeout=(15,30))
        r.raise_for_status()
        return r.content
    manifest, asset, number, _ = updates.verify_signed_manifest(read('json'), read('sig'))
    assert manifest['desktop']['revision'] == revision and str(number) == version and asset.platform == 'windows'
    return asset

old = signed(source, env['SOURCE_REVISION'])
new = signed(target, env['EXPECT_REVISION'])
exe = work / 'bin' / 'CtrlSpeak.exe'
exe.parent.mkdir()
with requests.get(old.url, stream=True, timeout=(15,80)) as r:
    r.raise_for_status()
    with exe.open('xb') as f:
        for block in r.iter_content(1024*1024):
            f.write(block)
            assert f.tell() <= old.size
updates.verify_file(exe, old)
native = work / 'ScreenReader.exe'
archive = CArchiveReader(str(exe))
native.write_bytes(archive.extract(next(k for k in archive.toc if k.replace(chr(92),'/')=='tools/assistant/ScreenReader.exe')))
del archive
profile = config_paths.get_config_dir()
assert profile.resolve().is_relative_to(work)
settings = profile / 'settings.json'
prefs_at_install=dict(config_paths.DEFAULT_SETTINGS, mode='client', transcription_backend='api',
    api_url="http://127.0.0.1:9", show_whats_new_on_update=False, reduced_motion=True,
    assistant_auto_enable=False, key_phrases_enabled=False, audio_cue_volume=17)
if source=="0.15.19":
    # The four assistant preferences introduced after the older release did not exist.
    for field in ("task_pace", "assistant_voice_followups", "assistant_speak_replies","key_phrases_pause_playback"):
        prefs_at_install.pop(field)
else:
    prefs_at_install.update(task_pace="quick",key_phrases_pause_playback=True)
settings.write_text(json.dumps(prefs_at_install))
marker = profile/'models'/'qa-model-marker.txt'
marker.write_text('keep me')

def in_sandbox(pid):
    try:
        return Path(psutil.Process(pid).exe()).resolve() == exe
    except (psutil.Error, OSError):
        return False

def owner(h):
    n = w.DWORD()
    if h:
        u.GetWindowThreadProcessId(h,c.byref(n))
    return n.value

def windows():
    result = []
    candidates = {p.pid for p in psutil.process_iter(['name']) if (p.info['name'] or '').lower()=='ctrlspeak.exe' and in_sandbox(p.pid)}
    @c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def add(h, v):
        pid = owner(h)
        if pid in candidates:
            cl, title = c.create_unicode_buffer(200), c.create_unicode_buffer(200)
            u.GetClassNameW(h, cl, len(cl))
            u.GetWindowTextW(h, title, len(title))
            result.append((h,pid,cl.value,title.value,bool(u.IsWindowVisible(h))))
        return True
    u.EnumWindows(add, 0)
    return result

def until(fn, label, limit=45):
    end = time.monotonic()+limit
    while time.monotonic()<end:
        result = fn()
        if result:
            return result
        time.sleep(.35)
    print("Process windows:", [item[2:] for item in windows()])
    print("Journal:", [(j['state'],j.get('transfer_mode')) for j in journals()])
    raise AssertionError(label)

def open_panel():
    def tray():
        handles = [(h,p) for h,p,cl,_,_ in windows() if re.fullmatch(r'CtrlSpeak\d+SystemTrayIcon',cl)]
        return handles if len(handles)==2 else None
    handles = until(tray, "Tray startup", 75)
    time.sleep(1)
    # Emulate the notification area delivering a left-button-up, solely to the
    # disposable client's two pystray HWNDs. Only the registered one has a handler.
    for h,pid in handles:
        assert owner(h)==pid and in_sandbox(pid)
        assert u.PostMessageW(h,0x400+11,0,0x202)
    print('Dispatched tray click to isolated frozen application.')
    return handles[0][1]

def click(button, title=None, wait=45):
    seen=set()
    def locate():
        for h,p,cl,name,visible in windows():
            if not visible or (title is not None and name!=title):
                continue
            result = subprocess.run([str(native),str(h),str(p),'scan'],capture_output=True,timeout=12)
            if result.returncode:
                continue
            for row in json.loads(result.stdout.decode('utf-8-sig')):
                if row['role'] not in ('button','tabitem'):
                    continue
                label=row['name'].replace('&','').strip()
                if label!=button:
                    continue
                left,top,width,height=row['rect']
                x,y=left+width//2,top+height//2
                on_top=lambda: u.GetAncestor(u.WindowFromPoint(w.POINT(x,y)),2)==h
                if on_top() and owner(h)==p and in_sandbox(p):
                    assert u.SetCursorPos(x,y)
                    time.sleep(.12)
                    if not (on_top() and owner(h)==p and in_sandbox(p)):
                        continue
                    u.mouse_event(2,0,0,0,0)
                    time.sleep(.075)
                    u.mouse_event(4,0,0,0,0)
                    print('Frozen click:',button,'|',name or 'tray','|',row['rect'])
                    return True
                if (label,x,y) not in seen:
                    seen.add((label,x,y))
                    print("Outside visible app surface:",label,x,y)
                    if title is None and button=='Updates':
                        rect=w.RECT()
                        u.GetWindowRect(w.HWND(h), c.byref(rect))
                        ax,ay=rect.left+124,rect.top+200
                        if u.GetAncestor(u.WindowFromPoint(w.POINT(ax,ay)),2)==h and in_sandbox(p):
                            u.SetCursorPos(ax,ay)
                            u.mouse_event(0x800,0,0,-480,0)
        return False
    until(locate,'Visible button '+button,wait)
    time.sleep(.5)

def journals():
    try:
        return [json.loads(f.read_text()) for f in (profile/'updates').glob('*/transaction.json')]
    except (OSError, ValueError):
        return []

def journal(state):
    records=journals()
    assert len(records)<=1
    if not records:
        return None
    row=records[0]
    assert row['state'] not in ('failed','rolled_back','cancelled'), row['state']
    return row if row['state']==state else None

def verify_controls(pid):
    # Keep screenshots inside a single foreground client area on the disposable runner.
    # No user data, credential entry, provider calls or screenshots of the desktop.
    from PIL import ImageGrab, ImageStat
    main=until(lambda:next((h for h,p,cl,t,v in windows()
                      if p==pid and t.startswith('CtrlSpeak '+target+' ') and v),None),'Management window')
    u.GetForegroundWindow.restype=w.HWND
    capture=Path('qa-views')
    capture.mkdir()
    def scroll_to(label, direction):
        # At the hosted runner's 976x640 client size several settings are below the fold.
        for step in range(10):
            assert in_sandbox(pid) and owner(main)==pid and u.GetForegroundWindow()==main
            rows=json.loads(subprocess.check_output([str(native),str(main),str(pid),'scan'],timeout=12).decode('utf-8-sig'))
            rect=w.RECT()
            assert u.GetWindowRect(w.HWND(main),c.byref(rect))
            for row in rows:
                x,y,ww,hh=row['rect']
                if row['name']==label and y>rect.top+45 and y+hh<rect.bottom-15:
                    print('Scrolled to', label, 'after',step,'wheel inputs')
                    return
            x,y=rect.right-60,rect.bottom-135
            assert u.GetAncestor(u.WindowFromPoint(w.POINT(x,y)),2)==main
            assert u.SetCursorPos(x,y)
            time.sleep(.1)
            assert u.GetAncestor(u.WindowFromPoint(w.POINT(x,y)),2)==main and in_sandbox(pid)
            u.mouse_event(0x0800,0,0,direction*480,0)
            time.sleep(.45)
        raise AssertionError('Did not find '+label)
    def inspect(page, expected):
        time.sleep(.65)
        assert in_sandbox(pid) and owner(main)==pid and u.GetForegroundWindow()==main
        rows=json.loads(subprocess.check_output([str(native),str(main),str(pid),'scan'],timeout=12).decode('utf-8-sig'))
        available={r['name'].strip() for r in rows}
        present=sorted(set(expected)&available)
        print('Accessible in', page, present)
        assert set(expected)<=available, sorted(set(expected)-available)
        image=ImageGrab.grab(window=main)
        assert owner(main)==pid and in_sandbox(pid) and u.GetForegroundWindow()==main
        assert 800<=image.width<=1320 and 540<=image.height<=900
        assert max(ImageStat.Stat(image).stddev[:3])>8, 'Blank image'
        image.save(capture/(page+'.png'))
        print('Captured isolated window', page, image.size)
    click('Commands')
    inspect('controls', ['Controls','Google AI','Workflows','Activity','Start assistant'])
    scroll_to('Ready on startup',-1)
    inspect('startup',['Ready on startup'])
    scroll_to('Google AI',1)
    click('Google AI')
    inspect('google',['Controls','Google AI','Workflows','Activity'])
    scroll_to('Rescan',-1)
    inspect('setup',['Rescan'])
    scroll_to('Activity',1)
    click('Activity')
    inspect('activity',['Controls','Google AI','Workflows','Activity'])
    click('Controls')
    click('Updates')

def run():
    initial=subprocess.Popen([str(exe)],cwd=exe.parent)
    started=open_panel()
    click("Updates")
    click("Check for updates")
    click("Download update")
    click("Yes","Download verified update?")
    ready=until(lambda:journal("ready_to_install"),"Downloaded and verified",280)
    assert ready['version']==target and ready['source_version']==source
    assert ready['transfer_mode']==env['TRANSFER']
    assert updates.sha256_file(exe)==old.sha256
    print("Prepared:",source,target,ready['transfer_mode'],ready['transfer_bytes'])
    click("Install and restart")
    click("Yes","Restart and install?")
    installed=until(lambda:journal('installed'),"Installation with real exit and restart",200)
    assert installed['original_pid']==started and installed['health_confirmed'] and installed['operation']=='update'
    assert initial.wait(timeout=15)==0 and not in_sandbox(started)
    updates.verify_file(exe,new)
    updates.verify_file(Path(installed['backup_path']),old)
    health=profile/'updates'/installed['transaction_id']/'health-response.json'
    assert json.loads(health.read_text())['version']==target
    assert marker.read_text()=='keep me'
    prefs=json.loads(settings.read_text())
    assert prefs['audio_cue_volume']==17 and not prefs['assistant_auto_enable'] and not prefs['key_phrases_enabled']
    if source=="0.15.19":
        assert not prefs.get("assistant_voice_followups") and not prefs.get("assistant_speak_replies")
        assert prefs.get("task_pace","balanced")=="balanced"
    else:
        assert prefs["task_pace"]=="quick" and prefs["key_phrases_pause_playback"] is True
    print("Preference migration verified",source)
    next_pid=open_panel()
    assert started!=next_pid
    click('Updates')
    until(lambda:any(vis and title.startswith('CtrlSpeak '+target+' ') and p==next_pid
                     for _,p,_,title,vis in windows()),'Active version after update')
    click('Check for updates')
    verify_controls(next_pid)
    print('FROZEN_UPGRADE',json.dumps(dict(client_controls=True,source=source,target=target,revision=env['EXPECT_REVISION'],sha256=new.sha256,
          real_exit=True,restart=True,backup=True,health=True,tray=True,preferences=True,models=True,
          transfer=installed['transfer_mode'],size=installed['transfer_bytes'])))

try:
    run()
finally:
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower()=='ctrlspeak.exe' and in_sandbox(p.pid):
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
