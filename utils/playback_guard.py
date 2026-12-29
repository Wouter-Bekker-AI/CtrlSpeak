"""Optional playback gate for passive wake phrases.

Only read the default Windows render endpoint's scalar peak. No loopback
stream, process names, playback samples or audio buffers ever enter this code.
Keep COM and device discovery off the PortAudio and Qt threads.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as ct
import math
import sys
import threading
import time
import uuid

PEAK_THRESHOLD = .002  # approximately -54 dBFS
QUIET_SECONDS = .65
STALE_SECONDS = .45
SAMPLE_SECONDS = .04
_REBIND_SECONDS = 1.5

# Windows SDK mmdeviceapi.h and endpointvolume.h. IUnknown occupies slots 0..2.
_ENUM_CLASS = "BCDE0395-E52F-467C-8E3D-C4579291692E"
_ENUM_IID = "A95664D2-9614-4F35-A746-DE8DB63617E6"
_METER_IID = "C02216F6-8C67-4B5B-9D00-D008E73E0064"
_PTR = ct.c_void_p
_OUT = ct.POINTER(_PTR)


def _guid(value):
    return (ct.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


def _invoke(obj, index, signature, *args):
    table = ct.cast(obj, ct.POINTER(ct.POINTER(_PTR))).contents
    method = ct.WINFUNCTYPE(ct.c_long, _PTR, *signature)(table[index])
    result = method(obj, *args)
    if result < 0:
        raise OSError("Windows audio meter unavailable")


@contextmanager
def windows_peak():
    """Open the multimedia render meter on the current worker thread."""
    if sys.platform != "win32":
        raise OSError("Windows playback meter unavailable")
    ole = ct.WinDLL("ole32")
    ole.CoInitializeEx.argtypes = [_PTR, ct.c_uint32]
    ole.CoCreateInstance.argtypes = [_PTR, _PTR, ct.c_uint32, _PTR, _OUT]
    ole.CoUninitialize.restype = None
    if ole.CoInitializeEx(None, 0) < 0:
        raise OSError("Audio worker could not start")
    enum, device, meter = _PTR(), _PTR(), _PTR()
    try:
        if ole.CoCreateInstance(_guid(_ENUM_CLASS), None, 1, _guid(_ENUM_IID), ct.byref(enum)) < 0:
            raise OSError("Default output unavailable")
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint(eRender, eMultimedia)
        _invoke(enum, 4, (ct.c_int, ct.c_int, _OUT), 0, 1, ct.byref(device))
        # IMMDevice::Activate(IAudioMeterInformation, CLSCTX_ALL)
        _invoke(device, 3, (_PTR, ct.c_uint32, _PTR, _OUT), _guid(_METER_IID), 23, None, ct.byref(meter))

        def sample():
            value = ct.c_float()
            _invoke(meter, 3, (ct.POINTER(ct.c_float),), ct.byref(value))
            return value.value

        yield sample
    finally:
        try:
            for handle in (meter, device, enum):
                if handle:
                    _invoke(handle, 2, ())  # IUnknown::Release
        finally:
            ole.CoUninitialize()


class PlaybackGuard:
    """A stale or missing measurement pauses the opted-in listener."""

    def __init__(self, *, meter=windows_peak, clock=time.monotonic):
        self._meter = meter
        self._clock = clock
        self._lock = threading.Lock()
        self._stop = None
        self._observed = None
        self._hold_until = 0.0

    def start(self):
        with self._lock:
            if self._stop is not None:
                return
            self._stop = stop = threading.Event()
            self._observed = None
            self._hold_until = self._clock() + QUIET_SECONDS
        threading.Thread(target=self._run, args=(stop,), daemon=True, name="CtrlSpeakOutputPeak").start()

    def stop(self):
        with self._lock:
            if self._stop:
                self._stop.set()
                self._stop = None
            self._observed = None

    def state(self) -> str:
        now = self._clock()
        with self._lock:
            if self._observed is None or now - self._observed > STALE_SECONDS:
                return "unavailable"
            return "playing" if now < self._hold_until else "quiet"

    def _record(self, stop, peak):
        now = self._clock()
        with self._lock:
            if stop is not self._stop:
                return
            if peak is None or not math.isfinite(peak) or not 0 <= peak <= 1:
                self._observed = None
                self._hold_until = now + QUIET_SECONDS
                return
            if self._observed is None or now - self._observed > STALE_SECONDS or peak >= PEAK_THRESHOLD:
                self._hold_until = now + QUIET_SECONDS
            self._observed = now

    def _run(self, stop):
        while not stop.is_set():
            try:
                with self._meter() as peak:
                    # Rebind after device changes without requiring a restart.
                    end = self._clock() + _REBIND_SECONDS
                    while not stop.is_set() and self._clock() < end:
                        self._record(stop, peak())
                        stop.wait(SAMPLE_SECONDS)
            except (OSError, ValueError, TypeError, AttributeError, ct.ArgumentError):
                self._record(stop, None)
                stop.wait(1.)
