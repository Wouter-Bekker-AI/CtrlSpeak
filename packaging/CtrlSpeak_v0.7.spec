# -*- mode: python ; coding: utf-8 -*-
"""Maintained cross-platform CtrlSpeak spec; its historical filename is stable."""
import os
import ssl
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata


block_cipher = None

if sys.argv and sys.argv[-1].endswith('.spec'):
    SPEC_FILE = Path(sys.argv[-1]).resolve()
elif sys.argv and sys.argv[0].endswith('.spec'):
    SPEC_FILE = Path(sys.argv[0]).resolve()
elif '__file__' in globals():
    SPEC_FILE = Path(__file__).resolve()
elif '__spec__' in globals() and getattr(__spec__, 'origin', None):  # type: ignore[name-defined]
    SPEC_FILE = Path(__spec__.origin).resolve()  # type: ignore[name-defined]
else:
    SPEC_FILE = Path(os.path.abspath('.')).resolve()

BASE_DIR = SPEC_FILE.parent
PROJECT_ROOT = BASE_DIR.parent
IS_WINDOWS = sys.platform.startswith('win')


def _collect_or_empty(collector, package_name):
    try:
        return collector(package_name)
    except Exception:
        return []


def _dedupe(items):
    seen = set()
    unique = []
    for entry in items:
        key = tuple(entry) if isinstance(entry, (list, tuple)) else entry
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique


third_party_datas = []
for pkg in (
    'faster_whisper',
    'ctranslate2',
    'huggingface_hub',
    'ffpyplayer',
    'pyautogui',
    'certifi',
    'requests',
    'aiohttp',
    'cryptography',
):
    third_party_datas.extend(_collect_or_empty(collect_data_files, pkg))

# Preserve Qt/PySide distribution metadata. Qt's supported
# PyInstaller hooks collect its shared libraries, platform plugins and QML modules.
for pkg in ('PySide6_Essentials', 'shiboken6'):
    third_party_datas.extend(copy_metadata(pkg))

# Some managed Python distributions load a companion CA policy file directly
# from ssl.py. Preserve that runtime policy when freezing such an interpreter.
runtime_ca_policy = Path(ssl.__file__).with_name('codex-rejected-cas.pem')
if runtime_ca_policy.is_file():
    third_party_datas.append((str(runtime_ca_policy), '.'))

icon_name = 'icon.ico' if IS_WINDOWS else 'icon.png'
asset_datas = [
    (str(PROJECT_ROOT / 'assets' / icon_name), 'assets'),
    (str(PROJECT_ROOT / 'assets' / 'test.wav'), 'assets'),
    (str(PROJECT_ROOT / 'assets' / 'fun_facts.txt'), 'assets'),
    (str(PROJECT_ROOT / 'assets' / 'TrueAI_Intro_Video.mp4'), 'assets'),
    (str(PROJECT_ROOT / 'assets' / 'aurora'), 'assets/aurora'),
    (str(PROJECT_ROOT / 'ui' / 'aurora'), 'ui/aurora'),
    (str(PROJECT_ROOT / 'packaging' / 'THIRD_PARTY_NOTICES.md'), 'licenses'),
    (str(PROJECT_ROOT / 'packaging' / 'licenses' / 'qt'), 'licenses/qt'),
]
patch_tool_root = PROJECT_ROOT / '.codex-tools' / 'xdelta3' / ('windows' if IS_WINDOWS else 'linux')
patch_tool = patch_tool_root / ('xdelta3.exe' if IS_WINDOWS else 'xdelta3')
asset_datas.append((str(patch_tool_root / 'LICENSE'), 'tools/xdelta3'))
asset_datas.append((str(PROJECT_ROOT / 'packaging' / 'THIRD_PARTY_NOTICES.md'), 'tools/xdelta3'))
asset_datas.append((str(patch_tool), 'tools/xdelta3'))
if IS_WINDOWS:
    import runpy
    reader = runpy.run_path(str(PROJECT_ROOT / "scripts/build_screen_reader.py"))["build"]()
    asset_datas.append((str(reader), 'tools/assistant'))
datas = _dedupe(third_party_datas + asset_datas)

third_party_binaries = []
for pkg in ('ctranslate2', 'ffpyplayer', 'faster_whisper', 'cryptography', 'av', 'pycares'):
    third_party_binaries.extend(_collect_or_empty(collect_dynamic_libs, pkg))
binaries = _dedupe(third_party_binaries)

common_hiddenimports = [
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtQml',
    'PySide6.QtQuick',
    'PySide6.QtQuickControls2',
    'PySide6.QtWidgets',
    'PySide6.QtSvg',
    'aiohttp',
    'aiodns',
    'pycares',
    'aiohttp.client',
    'aiohttp._http_parser',
    'aiohttp._http_writer',
    'aiohttp._websocket.mask',
    'av',
    'server.whisper_transcription.app.audio_transport',
    'cryptography',
    'cryptography.hazmat.primitives.asymmetric.ed25519',
    'ffpyplayer.player',
    'pyaudio',
    'pyautogui',
    'pystray',
    'pynput',
    'requests',
    'utils.audio_cues',
    'utils.agent_log',
    'utils.agent_routing',
    'utils.route_health',
    'utils.task_codex',
    'utils.task_gemini',
    'utils.annotations',
    'utils.task_batch',
    'utils.task_permissions',
    'utils.task_trace',
    'utils.task_evidence',
    'utils.screen_privacy',
    'utils.spoken_reply',
    'utils.guide_session',
    'utils.dictation_modes',
    'utils.dictation_runtime',
    'utils.dictation_integration',
    'utils.dictation_health',
    'utils.keyboard_guide',
    'utils.key_phrases',
    'utils.passive_listener',
    'utils.playback_guard',
    'utils.ui_state',
    'utils.ui_preferences',
    'utils.qt_gui',
    'utils.qt_bridge',
    'utils.qt_overlay',
    'utils.update_manager',
    'utils.update_helper',
    'utils.binary_delta',
    'utils.delta_tools',
]
if IS_WINDOWS:
    platform_hiddenimports = [
        'pystray._win32',
        'pynput._util.win32',
        'pynput.keyboard._win32',
        'pynput.mouse._win32',
        'utils.windows_input',
        'winsound',
    ]
    excludes = ['astroid', 'bs4', 'utils.linux_input', 'PyQt5', 'PyQt6', 'PySide2']
else:
    platform_hiddenimports = [
        'pystray._appindicator',
        'pystray._gtk',
        'pystray._xorg',
        'pynput._util.xorg',
        'pynput.keyboard._xorg',
        'pynput.mouse._xorg',
        'utils.hotkeys',
        'utils.linux_input',
    ]
    excludes = ['astroid', 'bs4', 'utils.windows_input', 'PyQt5', 'PyQt6', 'PySide2']

a = Analysis(
    [str(PROJECT_ROOT / 'main.py')],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=common_hiddenimports + platform_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='CtrlSpeak',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(PROJECT_ROOT / 'assets' / icon_name)],
    version=str(PROJECT_ROOT / 'packaging' / 'windows_version_info.txt') if IS_WINDOWS else None,
    onefile=True,
)
