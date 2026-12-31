"""Windows identity, accessibility inspection and legacy browser shortcuts."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from utils.command_intents import Unavailable, normalized

# A cold PowerShell and UI Automation startup can exceed six seconds on
# constrained Windows desktops. This only bounds the read. It never extends
# consent, which is checked again after the read and immediately at dispatch.
INSPECTION_TIMEOUT = 18
BROWSERS = {"chrome.exe": "Chrome", "msedge.exe": "Edge", "firefox.exe": "Firefox"}
APPS = {**BROWSERS, "notepad.exe": "Notepad", "calculatorapp.exe": "Calculator"}
SHORTCUTS = {
    "next tab": (0x11, 0x09), "previous tab": (0x11, 0x10, 0x09),
    "zoom in": (0x11, 0xBB), "zoom out": (0x11, 0xBD),
    "scroll up": (0x21,), "scroll down": (0x22,),
}


@dataclass(frozen=True)
class Target:
    hwnd: int
    pid: int
    focus: int
    app: str
    menu_open: bool = field(default=False, compare=False, repr=False)


def _ordinary_process(pid):
    """Fail closed if the OS cannot confirm an unelevated target."""
    from ctypes import wintypes as w
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.OpenProcess.restype = w.HANDLE
    process = kernel.OpenProcess(0x1000, False, pid)
    if not process:
        return False
    token = w.HANDLE()
    elevated, size = w.DWORD(), w.DWORD()
    try:
        if not security.OpenProcessToken(w.HANDLE(process), 8, ctypes.byref(token)):
            return False
        return bool(security.GetTokenInformation(token, 20, ctypes.byref(elevated),
                                                ctypes.sizeof(elevated), ctypes.byref(size))) and not elevated.value
    finally:
        if token.value:
            kernel.CloseHandle(token)
        kernel.CloseHandle(w.HANDLE(process))


def foreground():
    if sys.platform != "win32":
        return None
    from utils.windows_input import get_window_process_name, GUITHREADINFO
    from ctypes import wintypes as w
    u = ctypes.windll.user32
    hwnd = u.GetForegroundWindow()
    if not hwnd:
        return None
    pid = w.DWORD()
    thread = u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    gui = GUITHREADINFO()
    gui.cbSize = ctypes.sizeof(gui)
    if not thread or not u.GetGUIThreadInfo(thread, ctypes.byref(gui)):
        return None
    menu_open = bool(gui.flags & 0x02)
    process = get_window_process_name(hwnd)
    app = APPS.get(process, process.removesuffix(".exe"))
    if process == "applicationframehost.exe":
        title_buf = ctypes.create_unicode_buffer(256)
        u.GetWindowTextW(hwnd, title_buf, len(title_buf))
        clean_title = " ".join(title_buf.value.split())
        low = clean_title.casefold()
        if "calculator" in low:
            app = "Calculator"
        elif "settings" in low:
            app = "Settings"
        elif clean_title:
            app = clean_title
    if not app or u.GetForegroundWindow() != hwnd:
        return None
    return Target(hwnd, pid.value, gui.hwndFocus or gui.hwndActive or hwnd, app, menu_open=menu_open)


# A fixed program. No transcript, selected label or page content is evaluated as code.
# Only the explicit highlight path enumerates names. Never read editable field values.
_PROBE = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
# Load the exact .NET Framework assemblies. Avoid PowerShell's partial-name
# assembly search and module auto-discovery on every command.
foreach ($assembly in 'WindowsBase','UIAutomationTypes','UIAutomationClient') {
    [void][Reflection.Assembly]::Load($assembly + ', Version=4.0.0.0, Culture=neutral, PublicKeyToken=31bf3856ad364e35')
}
$ae = [System.Windows.Automation.AutomationElement]
$ct = [System.Windows.Automation.ControlType]
$ts = [System.Windows.Automation.TreeScope]
$root = $ae::FromHandle([IntPtr]$windowHandle)
$focus = $ae::FocusedElement
if (!$root -or !$focus -or $focus.Current.IsPassword -or $root.Current.ProcessId -ne $processNumber) { throw 'protected' }
$node = $focus
$walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
$inside = $false
for ($i=0; $i -lt 60 -and $node; $i++) {
    if ([System.Windows.Automation.Automation]::Compare($node,$root)) { $inside=$true; break }
    $node = $walker.GetParent($node)
}
if (!$inside) { throw 'focus' }
$output = @{ id=($focus.GetRuntimeId() -join '.'); tabs=@(); selected=''; labels=@() }
if ($labelsOnly) {
    $types = @($ct::Button,$ct::Hyperlink,$ct::CheckBox,$ct::TabItem,$ct::MenuItem,$ct::RadioButton)
    $filters = foreach ($kind in $types) {
        [System.Windows.Automation.PropertyCondition]::new($ae::ControlTypeProperty, $kind)
    }
    $cond = [System.Windows.Automation.OrCondition]::new([System.Windows.Automation.Condition[]]$filters)
    $items = $root.FindAll($ts::Descendants,$cond)
    if ($items.Count -gt 700) { throw 'too many' }
    foreach ($item in $items) {
        $c = $item.Current
        if ($c.IsOffscreen -or $c.IsPassword -or !$c.Name -or $c.Name.Length -gt 96) { continue }
        $r = $c.BoundingRectangle
        if (!$r.IsEmpty -and $r.Width -gt 0 -and $r.Height -gt 0) {
            $output.labels += @{ name=$c.Name; rect=@([int]$r.X,[int]$r.Y,[int]$r.Width,[int]$r.Height) }
        }
    }
} else {
    if ($focus.Current.ControlType -eq $ct::Edit -or $focus.Current.ControlType -eq $ct::ComboBox) { throw 'edit' }
    $cond = [System.Windows.Automation.PropertyCondition]::new($ae::ControlTypeProperty, $ct::TabItem)
    $tabs = $root.FindAll($ts::Descendants,$cond)
    if ($tabs.Count -gt 200) { throw 'too many' }
    foreach ($item in $tabs) {
        $id = $item.GetRuntimeId() -join '.'
        $output.tabs += $id
        if ($item.GetCurrentPropertyValue([System.Windows.Automation.SelectionItemPattern]::IsSelectedProperty) -eq $true) {
            if ($output.selected) { throw 'ambiguous' }
            $output.selected = $id
        }
    }
}
Import-Module ($PSHOME + '\Modules\Microsoft.PowerShell.Utility\Microsoft.PowerShell.Utility.psd1')
[Console]::WriteLine(($output | ConvertTo-Json -Depth 5 -Compress))
"""


def probe(target, labels):
    # Restrict the child to the Windows system runtime and a small clean environment.
    root = Path(os.environ["SystemRoot"])
    exe = root / "System32/WindowsPowerShell/v1.0/powershell.exe"
    prelude = (f"$windowHandle={int(target.hwnd)}; $processNumber={int(target.pid)}; "
               f"$labelsOnly={'$true' if labels else '$false'};\n")
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE",
                                      "LOCALAPPDATA", "APPDATA", "ProgramFiles", "ProgramFiles(x86)")
           if k in os.environ}
    env["PATH"] = str(root / "System32")
    # Use only the built-in modules. Scanning user and third-party module
    # directories can consume the entire inspection window on a cold start.
    env["PSModulePath"] = str(exe.parent / "Modules")
    try:
        out = subprocess.run([str(exe), "-NoProfile", "-NonInteractive", "-Mta", "-Command", prelude + _PROBE],
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=INSPECTION_TIMEOUT, env=env,
                             cwd=exe.parent, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
        return json.loads(out.stdout.decode("utf-8-sig"))
    except (ValueError, OSError, subprocess.SubprocessError):
        raise Unavailable("Could not inspect this window. Focus a normal browser page.") from None


def match_label(label, items):
    matches = [i["rect"] for i in items if normalized(i["name"]) == normalized(label)]
    if len(matches) != 1:
        raise Unavailable("Multiple matching controls." if matches else "No exact visible match.")
    x, y, w, h = map(int, matches[0])
    if not (0 < w <= 16384 and 0 < h <= 16384):
        raise Unavailable("Control has no usable bounds.")
    return [x, y, w, h]


def _inspect_window(target, labels):
    if not target or target.app not in APPS.values():
        raise Unavailable("Use a supported desktop window.")
    if not labels and target.app not in BROWSERS.values():
        raise Unavailable("Only Chrome, Edge and Firefox support shortcuts.")
    if target != foreground():
        raise Unavailable("The active window changed.")
    from utils.dictation_integration import desktop_target
    if sys.platform == "win32" and (not _ordinary_process(target.pid) or not desktop_target()):
        raise Unavailable("Protected desktop or elevated window. No action taken.")
    return probe(target, labels)


def visible_controls(target):
    return _inspect_window(target, True)["labels"]


def inspect(target, intent):
    info = _inspect_window(target, bool(intent.label))
    if intent.label:
        return match_label(intent.label, info["labels"])
    tabs = tuple(info["tabs"])
    if not info["id"] or not info["selected"] or info["selected"] not in tabs:
        raise Unavailable("Cannot identify the selected browser tab.")
    if intent.action.endswith(" tab") and len(tabs) < 2:
        raise Unavailable("Open a second browser tab first.")
    return info["id"], tabs, info["selected"]


_EXTENDED_VKS = frozenset({33, 34, 35, 36, 37, 38, 39, 40, 45, 46, 91, 92, 163, 165})
_KEYEVENTF_EXTENDEDKEY = 0x0001


def _vk_scan_and_flags(vk):
    flags = _KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
    scan = 0
    if sys.platform == "win32":
        try:
            u = ctypes.windll.user32
            fg = u.GetForegroundWindow()
            tid = u.GetWindowThreadProcessId(fg, None) if fg else 0
            layout = u.GetKeyboardLayout(tid)
            scan = int(u.MapVirtualKeyExW(vk, 0, layout)) & 0xFF
        except (AttributeError, OSError, TypeError, ValueError):
            scan = 0
    return scan, flags


def _send(keys, valid):
    from utils.windows_input import INPUT, _keyboard_event, _send_input, KEYEVENTF_KEYUP
    u = ctypes.windll.user32
    key_specs = [(k, *_vk_scan_and_flags(k)) for k in keys]
    events = ([_keyboard_event(vk=k, code=scan, flags=flags) for k, scan, flags in key_specs] +
              [_keyboard_event(vk=k, code=scan, flags=flags | KEYEVENTF_KEYUP)
               for k, scan, flags in reversed(key_specs)])
    packet = (INPUT * len(events))(*events)
    deadline = time.monotonic() + 0.25
    while True:
        if not valid():
            raise Unavailable("Input changed. No shortcut sent.")
        if not any(u.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 4, 16, 17, 18, 91, 92)):
            break
        if time.monotonic() >= deadline:
            raise Unavailable("Input changed. No shortcut sent.")
        time.sleep(0.01)
    sent = _send_input(len(events), packet, ctypes.sizeof(INPUT))
    if sent != len(events):
        if sent:
            for key, scan, flags in reversed(key_specs[:min(sent, len(key_specs))]):
                release = _keyboard_event(vk=key, code=scan, flags=flags | KEYEVENTF_KEYUP)
                _send_input(1, ctypes.byref(release), ctypes.sizeof(INPUT))
        raise Unavailable("Shortcut incomplete. Check the browser. No retry.")


def execute(target, intent, evidence, valid):
    if (intent.label or intent.action not in SHORTCUTS or not valid()
            or inspect(target, intent) != evidence or not valid()):
        raise Unavailable("Browser or tab changed. No shortcut sent.")
    _send(SHORTCUTS[intent.action], valid)
    if intent.action.endswith(" tab"):
        _, tabs, selected = evidence
        delta = 1 if intent.action == "next tab" else -1
        expected = tabs[(tabs.index(selected) + delta) % len(tabs)]
        try:
            if foreground() == target and probe(target, False)["selected"] == expected:
                return "Verified · Selected the requested tab."
        except Unavailable:
            pass
    return "Shortcut sent · Effect unverified. No retry."
