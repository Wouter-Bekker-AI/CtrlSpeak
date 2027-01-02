"""Desktop wiring for the 0.8 dictation controller; no side effects on import."""
from __future__ import annotations

import ctypes
import sys
import threading
import time
import wave

from utils.dictation_modes import DictationGestures, GestureAction
from utils.dictation_runtime import DictationSession
from utils.hotkeys import gesture_key_name, held_windows_shortcuts, retire_observer, windows_hook_installed
from utils.request_control import request_control


KEY_LABELS = {"ctrl_r": "Right Ctrl", "ctrl_l": "Left Ctrl", "f8": "F8", "f9": "F9", "f10": "F10"}
TARGET_POLL_SECONDS = 0.1
LLMHF_INJECTED = 0x00000001
LLMHF_LOWER_IL_INJECTED = 0x00000002
_LLMHF_ANY_INJECTED = LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED


def _win32_mouse_event_filter(_msg, data):
    """Ignore Windows injected mouse events so CtrlSpeak's SendInput never self-cancels."""
    flags = int(getattr(data, "flags", 0) or 0)
    return not bool(flags & _LLMHF_ANY_INJECTED)


def desktop_target():
    """Read target identity only. Never activates a window or moves the caret."""
    if sys.platform.startswith("win"):
        from utils.windows_input import get_focused_control
        user32 = ctypes.windll.user32
        user32.OpenInputDesktop.restype = ctypes.c_void_p
        user32.CloseDesktop.argtypes = [ctypes.c_void_p]
        desktop = user32.OpenInputDesktop(0, False, 0x0001)
        if not desktop:
            return None
        try:
            name = ctypes.create_unicode_buffer(128)
            needed = ctypes.c_ulong()
            user32.GetUserObjectInformationW.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                       ctypes.c_void_p, ctypes.c_ulong,
                                                       ctypes.POINTER(ctypes.c_ulong)]
            if not user32.GetUserObjectInformationW(desktop, 2, name, ctypes.sizeof(name), ctypes.byref(needed)):
                return None
            if name.value.lower() != "default":
                return None
            return get_focused_control() or None
        finally:
            user32.CloseDesktop(desktop)
    if sys.platform.startswith("linux"):
        try:
            from Xlib.display import Display
            connection = Display()
            try:
                focus = connection.get_input_focus().focus
                return getattr(focus, "id", None)
            finally:
                connection.close()
        except Exception:
            return None
    return None


class DesktopDictationController:
    def __init__(self, host):
        self.host = host
        self.commands = getattr(host, "commands", None)
        self._command_down = None
        self._agent_bar_down = None
        self.lock = threading.RLock()
        try:
            self.gestures = DictationGestures(
                primary_key=str(host.settings.get("dictation_primary_key", "ctrl_r")),
                secondary_key=str(host.settings.get("dictation_secondary_key", "ctrl_l")))
        except ValueError:
            self.gestures = DictationGestures()
        self.session: DictationSession | None = None
        self.hold_committed = False
        self.provisional = False
        self.pending_start: tuple[str, float] | None = None
        self._last_start_notice = float("-inf")
        self.stop = threading.Event()
        self.mouse = None
        self.mouse_ready = False
        self.finished_notified = False
        self.sending = threading.Event()
        self._closed = False
        self._started = False
        self._preserve_gesture_cancel = False
        self.resume_requested = threading.Event()
        self.keyboard_fault = False
        self._await_release = set()
        self._paused_for_resume = False
        self.monitor = threading.Thread(target=self._monitor, name="CtrlSpeakDictationControls", daemon=True)

    def _start_mouse(self):
        from pynput import mouse
        options = {"win32_event_filter": _win32_mouse_event_filter} if sys.platform.startswith("win") else {}
        self.mouse = mouse.Listener(on_click=self._click, on_scroll=self._scroll, **options)
        self.mouse.start()
        self.mouse_ready = not self.resume_requested.is_set()

    def start(self):
        with self.lock:
            if self._closed:
                raise RuntimeError("A stopped dictation controller cannot restart")
            if self._started:
                return
            self._started = True
        try:
            self._start_mouse()
        except Exception:
            self.mouse_ready = False
            if not retire_observer(self.mouse, timeout=.25):
                self.host.logger.warning("Could not finish closing a failed mouse observer")
            self.host.logger.warning("Live dictation unavailable: physical mouse observer could not start")
        try:
            self.monitor.start()
        except Exception:
            self.shutdown(timeout=0.5)
            raise

    def busy(self):
        return self.session is not None and not self.session.done.is_set()

    def status(self):
        state = self.session.status() if self.session else {
            "mode": "hold", "active": False, "muted": False, "editing": False,
            "pending_count": 0, "queued_count": 0, "stage": "idle", "error": None}
        state["primary_label"] = KEY_LABELS[self.gestures.primary_key]
        state["secondary_label"] = KEY_LABELS[self.gestures.secondary_key]
        return state

    def _mode(self):
        if self.busy():
            return self.session.mode
        return "hold" if self.hold_committed and self.host.recording else None

    def listen_hands_free(self):
        """Start listening directly from the non-activating assistant dock."""
        cmd = self.commands
        with self.lock:
            if (not cmd or not cmd.assistant.enabled or self._closed or self._command_down or
                    self._await_release or self.resume_requested.is_set() or self.keyboard_fault or
                    self.gestures.keys_down or self.pending_start or self.busy() or not self.mouse_ready
                    or not self.mouse or not self.mouse.is_alive()):
                return False
            with self.host._transcription_state_lock:
                if self.host.is_transcription_busy() or not self.host.client_enabled:
                    return False
                with cmd.lock:
                    if not cmd.assistant.enabled or cmd.busy():
                        return False
                    self.gestures.reset()
                    cmd.assistant.live = True
                    if cmd.start(continuing=True):
                        return True
                    cmd.assistant.live = False
                    return False

    def _agent_bar_hotkey(self) -> str:
        raw = str((getattr(self.host, "settings", None) or {}).get("agent_bar_hotkey", "") or "").strip().lower()
        if raw not in {"ctrl+space", "alt+space", "f8", "f9", "f10"}:
            return ""
        if raw in (self.gestures.primary_key, self.gestures.secondary_key):
            return ""
        return raw

    def _trigger_agent_bar_toggle(self) -> bool:
        cmd = self.commands
        if (not cmd or self._closed or self._await_release or self.resume_requested.is_set()
                or self.keyboard_fault or self.busy() or self.hold_committed or self.pending_start):
            return False
        if not self.host.client_enabled:
            return False
        # Abort any tentative <200ms Ctrl hold pre-roll without submitting audio
        # so Ctrl+Space never leaks into dictation.
        had_provisional = self.provisional
        if had_provisional:
            self._abort_hold()
        held_dictation = self.gestures.keys_down & {self.gestures.primary_key, self.gestures.secondary_key}
        self.gestures.reset()
        if held_dictation:
            self._await_release.update(held_dictation)
        lock = getattr(self.host, "_transcription_state_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            if not had_provisional and self.host.is_transcription_busy():
                return False
            with cmd.lock:
                if not cmd.enabled or not cmd.assistant.enabled or not cmd.assistant.tasks:
                    if cmd.busy():
                        return False
                    if not cmd.enabled:
                        cmd.configure(True, True, True, cmd.key)
                    cmd.assistant.enabled = True
                    effective = getattr(cmd, "effective_task_provider", None)
                    if callable(effective):
                        if effective(force=True):
                            cmd.assistant.tasks = True
                    else:
                        provider = getattr(cmd, "task_provider", "") or ""
                        openai_ready = bool(getattr(cmd, "openai_tasks_ready", lambda: False)())
                        if (provider == "openai" and openai_ready) or (not provider and openai_ready) or cmd.planner or cmd.decision.enabled:
                            cmd.assistant.tasks = True
                cmd.agent_bar_toggle_seq = getattr(cmd, "agent_bar_toggle_seq", 0) + 1
        finally:
            if lock is not None:
                lock.release()
        self._changed()
        return True

    def command_edge(self, key, down):
        """Called only for physical Windows command/Agent Bar hotkeys, before normal dispatch."""
        cmd = self.commands
        if not cmd:
            return False
        with self.lock:
            if key == self._agent_bar_down:
                if not down:
                    self._agent_bar_down = None
                return True
            agent_hotkey = self._agent_bar_hotkey()
            is_agent_hotkey = bool(agent_hotkey and key == agent_hotkey and (
                agent_hotkey in ("ctrl+space", "alt+space") or not cmd.enabled or key != cmd.key
            ))
            if is_agent_hotkey:
                if not down:
                    return False
                if self._trigger_agent_bar_toggle():
                    self._agent_bar_down = key
                    return True
                return False
            if not (cmd.enabled or self._command_down):
                return False
            if key == self._command_down:
                if not down:
                    self._command_down = None
                    cmd.release()
                return True
            if (not down or key != cmd.key or not cmd.enabled or self._closed or
                    self._await_release or self.resume_requested.is_set() or self.keyboard_fault or
                    self.gestures.keys_down or self.pending_start or self.busy() or
                    key in (self.gestures.primary_key, self.gestures.secondary_key)):
                return False
            self._command_down = key
            if cmd.busy():
                cmd.cancel()
                return True
            if not self.mouse_ready or not self.mouse or not self.mouse.is_alive():
                self.host.notify("Commands paused. Restart the client to restore the mouse guard.")
                return True
            with self.host._transcription_state_lock:
                if not self.host.is_transcription_busy() and self.host.client_enabled:
                    self.gestures.reset()
                    cmd.start()
            return True

    def _has_persistent_card(self) -> bool:
        cmd = self.commands
        if not cmd or cmd.busy():
            return False
        card_fn = getattr(cmd, "conversation_card", None)
        if callable(card_fn):
            try:
                return bool((card_fn() or {}).get("persistentCard"))
            except Exception:
                return False
        return False

    def _is_passive_continuous_listening(self) -> bool:
        cmd = self.commands
        if not cmd or not cmd.enabled:
            return False
        cont_fn = getattr(cmd, "continuous_listening_enabled", None)
        if not (callable(cont_fn) and cont_fn()):
            return False
        if not getattr(cmd.assistant, "live", False) or getattr(cmd, "followup_until", 0.0):
            return False
        job = getattr(cmd, "request", None)
        if job is None:
            return True
        return getattr(cmd, "phase", None) == "listening" and getattr(job, "task", None) is None

    def press(self, key):
        if self._closed or self.resume_requested.is_set() or self.keyboard_fault:
            return
        if self.sending.is_set() and not sys.platform.startswith("win"):
            return
        name = gesture_key_name(key)
        with self.lock:
            if self._closed or not self.host.client_enabled or self.resume_requested.is_set():
                return
            if self._await_release:
                if name in (self.gestures.primary_key, self.gestures.secondary_key):
                    self._await_release.add(name)
                return
            if self.commands and self.commands.enabled:
                is_dictation_key = name in (self.gestures.primary_key, self.gestures.secondary_key)
                passive_listen = self._is_passive_continuous_listening()
                if is_dictation_key:
                    yielder = getattr(self.commands, "yield_listening_for_dictation", None)
                    if passive_listen and callable(yielder):
                        yielder()
                    else:
                        speaker = getattr(self.commands, "speaker", None)
                        if speaker is not None:
                            if not self.commands.busy():
                                self.commands.pause_listening()
                            else:
                                speaker.stop()
                dock_focused = bool(getattr(self.commands, "dock_input_focused", False))
                if not dock_focused and getattr(self.commands, "annotations", None):
                    self.commands.marks_after_input()
                if name == "esc":
                    self.commands.cancel()
                elif is_dictation_key:
                    if not passive_listen and (self.commands.busy() or (not dock_focused and not self._has_persistent_card())):
                        self.commands.cancel()
                elif not passive_listen and (self.commands.busy() or (not dock_focused and not self._has_persistent_card())):
                    self.commands.cancel()
            self.host._observe_pynput_press(key)
            actions = self.gestures.press(name, mode=self._mode())
            if self.busy():
                self.session.set_keys_held(True)
                if name not in {self.gestures.primary_key, self.gestures.secondary_key, "esc"}:
                    self.session.physical_edit()
            # Pre-roll: capture immediately, but don't show/sound until a hold
            # is recognised. Short taps and ordinary Ctrl shortcuts are discarded.
            if (name == self.gestures.primary_key and self._mode() is None
                    and len(self.gestures.keys_down) == 1 and not self.host.is_transcription_busy()):
                self.provisional = True
                self.host._hold_gesture_tentative = True
                self.host.on_press("Key.ctrl_r")
            if self.provisional and name != self.gestures.primary_key:
                self._abort_hold()
            self._actions(actions)

    def release(self, key):
        if self._closed or self.resume_requested.is_set() or self.keyboard_fault:
            return
        if self.sending.is_set() and not sys.platform.startswith("win"):
            return
        name = gesture_key_name(key)
        with self.lock:
            if self._closed or self.resume_requested.is_set():
                return
            if name in self._await_release:
                self._await_release.discard(name)
                return
            self.host._observe_pynput_release(key)
            actions = self.gestures.release(name, mode=self._mode())
            if self.busy():
                self.session.set_keys_held(bool(self.gestures.keys_down))
            if name == self.gestures.primary_key and self.provisional and not self.hold_committed:
                self._abort_hold()
            self._actions(actions)

    def _abort_hold(self):
        self.provisional = False
        self.hold_committed = False
        if self.host.recording:
            # A short first tap cancels only provisional microphone capture;
            # retain the recognizer's tap window for a possible double-tap.
            self._preserve_gesture_cancel = True
            try:
                self.host.cancel_active_transcription()
            finally:
                self._preserve_gesture_cancel = False

    def _actions(self, actions):
        for action in actions:
            if action == GestureAction.START_HOLD:
                if self.host.recording:
                    self.hold_committed = True
                    self.provisional = False
                    self.host._hold_gesture_tentative = False
                    self.host._show_recording_overlay()
                    self.host.play_ui_cue(self.host.CueKind.RECORDING_STARTED)
                else:
                    # Do not start belatedly when a previous request releases
                    # the mic. Explain the rejected hold, with bounded noise.
                    now = time.monotonic()
                    if now - self._last_start_notice >= 2.0:
                        self._last_start_notice = now
                        busy = self.host.is_transcription_busy()
                        self.host.logger.warning("Recording shortcut ignored [%s]", "busy" if busy else "not_ready")
                        self.host.notify(
                            "The previous transcription or microphone cleanup is still finishing. Release the recording key and try again when ready."
                            if busy else "Recording could not start. Check Capture for client/microphone status, then release the recording key and try again.")
            elif action in {GestureAction.START_HANDS_FREE, GestureAction.START_LIVE}:
                mode = "live" if action == GestureAction.START_LIVE else "hands_free"
                self.pending_start = (mode, time.monotonic() + 1.0)
            elif action == GestureAction.FINISH:
                if self.busy():
                    self.session.finish()
                elif self.hold_committed:
                    self.host.on_release("Key.ctrl_r")
                self.hold_committed = False
            elif action == GestureAction.TOGGLE_MUTE:
                if self.busy():
                    self.toggle_mute()
                    self.host._clear_waveform_buffers()
            elif action == GestureAction.ABORT_HOLD:
                self._abort_hold()
            elif action == GestureAction.CANCEL:
                self.cancel()
                self.host.cancel_active_transcription()

    def _click(self, x, y, button, pressed, injected=False):
        if injected:
            return
        if not self._closed and pressed and self.commands and self.commands.enabled:
            in_dock = False
            dock_rect = getattr(self.commands, "dock_rect", None)
            if dock_rect and getattr(button, "name", "") == "left":
                a, b, w, h = dock_rect
                in_dock = a <= x < a + w and b <= y < b + h
                if in_dock and self.commands.busy():
                    # Mouse-down arrives before the QML Type button. Cut the
                    # mic immediately, keeping the question for the typed answer.
                    # Every other busy phase still honors physical takeover.
                    pause = getattr(self.commands, "pause_listening", None)
                    in_dock = (getattr(self.commands, "phase", None) == "listening"
                               and callable(pause) and pause())
            if not in_dock and getattr(self.commands, "annotations", None):
                self.commands.marks_after_input((x, y) if getattr(button, "name", "") == "left" else None)
            if not in_dock and not self._has_persistent_card() and not self._is_passive_continuous_listening():
                self.commands.mouse(x, y, getattr(button, "name", "") == "left")
        if not self._closed and pressed and self.busy():
            self.session.physical_edit()

    def _scroll(self, *args):
        if len(args) >= 5 and bool(args[4]):
            return
        if not self._closed and self.commands and self.commands.enabled:
            if getattr(self.commands, "annotations", None):
                self.commands.marks_after_input()
            job = self.commands.request
            expected_scroll = False
            if job and job.delivered:
                if job.intent and job.intent.action.startswith("scroll "):
                    expected_scroll = True
                elif getattr(job, "task", None) is not None and isinstance(job.delivered, tuple) and len(job.delivered) == 2:
                    if len(args) >= 2:
                        a, b = job.delivered
                        expected_scroll = abs(a - args[0]) <= 4 and abs(b - args[1]) <= 4
                    else:
                        expected_scroll = True
            if not self._has_persistent_card() and not expected_scroll and not self._is_passive_continuous_listening():
                self.commands.cancel()
        if not self._closed and self.busy():
            self.session.physical_edit()

    def _changed(self):
        self.host._refresh_tray_menu()
        self.host.schedule_management_refresh()

    def toggle_mute(self):
        with self.lock:
            if not self.busy():
                return False
            if self.resume_requested.is_set() or self.keyboard_fault or (
                self.session.mode == "live" and not self.mouse_ready
            ):
                return self.session.muted
            muted = self.session.toggle_mute()
            if not muted:
                self._paused_for_resume = False
            return muted

    def start_mode(self, mode):
        with self.lock:
            if self._closed or self.resume_requested.is_set() or self.keyboard_fault:
                return False
            if mode not in {"hands_free", "live"}:
                raise ValueError("Unknown dictation mode")
            if self.busy() or self.host.is_transcription_busy():
                return False
            if self.session and self.session.pending_text():
                self.host.notify("Copy or discard the pending transcript before starting another session.")
                return False
            if not self.host.client_enabled or not self.host._client_hotkey_available():
                return False
            if mode == "live" and (not self.host.settings.get("dictation_live_enabled", False) or not self.mouse_ready):
                self.host.notify("Enable Live Dictation on the Capture page first. A working keyboard/mouse observer is required.")
                return False
            if mode == "live" and not sys.platform.startswith("win"):
                self.host.notify("Live Dictation currently requires Windows physical-input guards. Hold and hands-free remain available on X11.")
                return False
            if desktop_target() is None:
                self.host.notify("Cannot identify the active desktop target. Focus an editor and try again.")
                return False
            self.host._hold_gesture_tentative = False
            self.host._prepare_ui_session_for_recording()
            self.finished_notified = False
            self._paused_for_resume = False
            self.session = DictationSession(mode, capture=self._capture, transcribe=self._transcribe,
                                            deliver=self._deliver, target=desktop_target,
                                            changed=self._changed, level=self._level)
            self.host._failed_recording.discard()
            self.host._set_pyaudio_capture_pending(True)
            try:
                self.session.start()
            except Exception:
                self.host._set_pyaudio_capture_pending(False)
                self.session = None
                self.host.transcription_ui_session.fail("microphone_failed")
                raise
            self.host._show_recording_overlay()
            self.host.play_ui_cue(self.host.CueKind.RECORDING_STARTED)
            self._changed()
            return True

    def _level(self, pcm):
        self.host._push_waveform_bytes(pcm)
        self.host.transcription_ui_session.update_level_pcm16(pcm)

    def _capture(self, stop, feed, token):
        h = self.host
        try:
            with h._managed_pyaudio(blocking=True) as pa:
                options = dict(format=h.FORMAT, channels=h.CHANNELS, rate=h.RATE,
                               input=True, frames_per_buffer=h.CHUNKSIZE)
                device = h._resolve_input_device_index(pa)
                if device is not None:
                    options["input_device_index"] = device
                stream = None
                stream_epoch = None
                try:
                    while not stop.is_set():
                        before_read = token()
                        # Close the input stream while muted. Reopen on every
                        # mute generation, including a rapid mute/unmute between
                        # loop iterations, so old device buffers cannot leak.
                        if stream is not None and (before_read[1] or stream_epoch != before_read[0]):
                            closing_stream = stream
                            stream = None
                            try:
                                closing_stream.stop_stream()
                            finally:
                                closing_stream.close()
                        if before_read[1]:
                            stop.wait(0.02)
                            continue
                        if stream is None:
                            try:
                                stream = pa.open(**options)
                            except Exception:
                                if "input_device_index" not in options:
                                    raise
                                options.pop("input_device_index")
                                stream = pa.open(**options)
                            stream_epoch = before_read[0]
                        pcm = stream.read(h.CHUNKSIZE)
                        feed(pcm, before_read)
                finally:
                    if stream is not None:
                        try:
                            stream.stop_stream()
                        finally:
                            stream.close()
        finally:
            h._set_pyaudio_capture_pending(False)

    def _transcribe(self, pcm, cancel):
        from utils.models import transcribe_audio_result
        h = self.host
        path = h.create_recording_file_path()
        try:
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(h.CHANNELS)
                audio.setsampwidth(2)
                audio.setframerate(h.RATE)
                audio.writeframes(pcm)
            with request_control(cancel):
                result = transcribe_audio_result(str(path), play_feedback=False)
            if result is None:
                raise RuntimeError("No transcription result")
            return result
        except Exception as exc:
            if getattr(exc, "retryable", False) and not cancel.is_set():
                h._failed_recording.retain(path)
            h.logger.warning("Continuous transcription failed: %s", h._safe_error_category(exc))
            raise
        finally:
            h.cleanup_recording_file(path)

    def _deliver(self, result, guard):
        self.sending.set()
        try:
            with request_control(guard):
                self.host.inject_transcription_result(result)
        finally:
            self.sending.clear()

    def cancel(self):
        with self.lock:
            self.pending_start = None
            if not self._preserve_gesture_cancel:
                self.gestures.reset()
                self.hold_committed = False
                self.provisional = False
            if self.busy():
                self.session.abort()
                return True
            return False

    def shutdown(self, timeout=2.5):
        deadline = time.monotonic() + max(0.0, float(timeout))
        self._closed = True
        self.stop.set()
        self.cancel()
        self.mouse_ready = False
        mouse_done = retire_observer(self.mouse, timeout=max(0., deadline - time.monotonic()))
        if not mouse_done:
            self.host.logger.warning("Could not stop the physical mouse observer")
        session_done = True
        if self.session:
            session_done = self.session.done.wait(max(0.0, deadline - time.monotonic()))
        threads = [self.monitor]  # mouse already joined against this same deadline.
        if self.commands:
            self.commands.cancel()
            if self.commands.worker:
                threads.append(self.commands.worker)
        if self.session:
            threads.extend((self.session.reader, self.session.worker))
        remaining_owners = not mouse_done
        for thread in threads:
            if thread is None:
                continue
            if thread is threading.current_thread():
                remaining_owners = True
                continue
            try:
                if thread.is_alive():
                    thread.join(timeout=max(0.0, deadline - time.monotonic()))
                remaining_owners = remaining_owners or thread.is_alive()
            except RuntimeError:
                # A constructed but unstarted Thread has no live ownership.
                remaining_owners = remaining_owners or thread.is_alive()
            except Exception:
                remaining_owners = True
                self.host.logger.warning("A dictation worker could not be confirmed stopped")
        complete = session_done and not remaining_owners
        if not complete:
            self.host.logger.warning("Continuous dictation is still releasing its workers")
        return complete

    def _reset_input_after_gap(self):
        with self.lock:
            if self.commands:
                self.commands.cancel()
            self._command_down = None
            self._agent_bar_down = None
            self.gestures.reset()
            self._await_release.clear()
            self.pending_start = None
            self.hold_committed = self.provisional = False
            self.host._feedback_modifiers.clear()
            if self.host._feedback_coordinator is not None:
                self.host._feedback_coordinator.forget_target()
            if self.busy():
                self.session.pause_for_input_recovery()
                self._paused_for_resume = True
            elif self.host.recording:
                # Never turn an unobserved physical release into an upload.
                self.host.cancel_active_transcription()
            self.host._hold_gesture_tentative = False

    def _recover_windows_observers(self):
        """Runs on this controller's existing monitor, not Tk or a hook callback."""
        previous = self.host.listener
        try:
            if self._closed or not self.host.client_enabled or previous is None:
                return
            self._reset_input_after_gap()
            self.keyboard_fault = True
            self.mouse_ready = False
            # Don't hold any lifecycle/controller lock while a hook's callback
            # may be unwinding. No new observer of that kind until join proves exit.
            if not retire_observer(previous):
                raise RuntimeError("Previous keyboard observer is still stopping")
            replacement = self.host._replace_keyboard_after_resume(self, previous)
            if replacement is None:
                return
            if not windows_hook_installed(replacement, self.stop):
                retire_observer(replacement)
                raise RuntimeError("New keyboard hook did not register")
            self.keyboard_fault = False
            if not retire_observer(self.mouse):
                raise RuntimeError("Previous mouse observer is still stopping")
            with self.lock:
                if self._closed or not self.host.client_enabled:
                    return
                self.mouse = None
                self._start_mouse()
                new_mouse = self.mouse
            if not windows_hook_installed(new_mouse, self.stop):
                retire_observer(new_mouse)
                raise RuntimeError("New mouse hook did not register")
            with self.lock:
                if self._closed or not self.host.client_enabled:
                    return
                self.mouse_ready = True
            self.host.logger.info("Windows input observers rearmed after resume")
        except Exception:
            self.host.logger.exception("Windows input recovery failed")
            if not self._closed and self.host.client_enabled:
                self.host.notify("Input recovery did not finish. Use System → Stop client, then Start client. "
                                 "If shortcuts remain unavailable, restart CtrlSpeak.")
        finally:
            with self.lock:
                try:
                    if not self._closed and self.host.client_enabled and not self.keyboard_fault:
                        self._await_release = held_windows_shortcuts(self.gestures.primary_key, self.gestures.secondary_key)
                        if self.commands and self.commands.enabled:
                            self._await_release.update(held_windows_shortcuts(self.commands.key, self.commands.key))
                except Exception:
                    self.keyboard_fault = True
                    self.host.logger.exception("Could not confirm shortcut key state after resume")
                    self.host.notify("Shortcuts are paused. Use System → Stop client, then Start client.")
                finally:
                    self.resume_requested.clear()
            self._changed()

    def _monitor(self):
        last = time.monotonic()
        next_target_poll = last
        while not self.stop.wait(0.02):
            try:
                now = time.monotonic()
                recovered = self.resume_requested.is_set()
                if recovered:
                    self._recover_windows_observers()
                with self.lock:
                    if not recovered and now - last > 5:
                        if sys.platform == "win32":
                            self._reset_input_after_gap()
                        else:
                            self.cancel()
                            self.gestures.reset()
                    last = now
                    if self.commands and self.commands.enabled:
                        healthy = bool(self.mouse_ready and self.mouse and self.mouse.is_alive()
                                       and self.host.listener and self.host.listener.is_alive())
                        cmd = self.commands
                        cmd.poll(healthy)
                        if (healthy and getattr(cmd, "_resume_live_after_dictation", False)
                                and not cmd.busy() and not self.gestures.keys_down
                                and not self._command_down and not self.busy()
                                and not self._await_release and not self.keyboard_fault
                                and not self.pending_start):
                            with self.host._transcription_state_lock:
                                if not self.host.is_transcription_busy():
                                    with cmd.lock:
                                        cmd._resume_live_after_dictation = False
                                        if cmd.continuous_listening_enabled() and not cmd.ask_only and not cmd.guide:
                                            cmd.assistant.live = True
                                            cmd.listen_after = max(cmd.listen_after, cmd.clock() + 0.45)
                        if (healthy and cmd.assistant.live and now >= cmd.listen_after and not cmd.busy()
                                and not self.gestures.keys_down and not self._command_down and not self.busy()
                                and not self._await_release and not self.keyboard_fault and not self.pending_start):
                            with self.host._transcription_state_lock:
                                if not self.host.is_transcription_busy() and cmd.assistant.live:
                                    cmd.start(continuing=True)
                    self._actions(self.gestures.tick(mode=self._mode()))
                    if self.pending_start:
                        mode, deadline = self.pending_start
                        if not self.host.is_transcription_busy() and not self.gestures.keys_down:
                            self.pending_start = None
                            self.start_mode(mode)
                        elif now > deadline:
                            self.pending_start = None
                            self.host.notify("Microphone is still closing; try the dictation shortcut again.")
                    session = self.session
                    if session and not session.done.is_set():
                        if now >= next_target_poll and not session.cancel.is_set():
                            next_target_poll = now + TARGET_POLL_SECONDS
                            # Gesture recognition still ticks at 20 ms; desktop
                            # identity is a more expensive, bounded 10 Hz poll.
                            # Delivery independently rechecks its target per batch.
                            keyboard_observer = getattr(self.host, "listener", None)
                            if self._paused_for_resume and session.muted:
                                # A locked desktop is expected after wake. The mic
                                # and delivery are already gated until explicit unmute.
                                pass
                            elif keyboard_observer is not None and not keyboard_observer.is_alive():
                                self.mouse_ready = False
                                session.abort()
                                self.host.notify("Dictation stopped because its keyboard observer disconnected. Restart CtrlSpeak before dictating again.")
                            elif session.mode == "live" and self.mouse is not None and not self.mouse.is_alive():
                                self.mouse_ready = False
                                session.abort()
                                self.host.notify("Live Dictation stopped because its physical mouse observer disconnected. Restart CtrlSpeak before using Live Dictation again.")
                            elif desktop_target() is None:
                                session.abort()
                            else:
                                session.check_target()
                    elif session and not self.finished_notified:
                        self.finished_notified = True
                        ui = self.host.transcription_ui_session
                        if session.cancel.is_set():
                            ui.cancel()
                        elif session.error:
                            ui.fail("unexpected_error")
                        else:
                            if ui.phase == self.host.UiPhase.RECORDING:
                                ui.begin_processing()
                            ui.complete(session.last_metadata, elapsed_ms=(now - session.started) * 1000)
                        if session.committed:
                            self.host.remember_last_transcript("".join(session.committed))
                        self.host._set_terminal_overlay_hide(4000 if session.pending else 1600)
                        self._changed()
            except Exception:
                self.host.logger.exception("Dictation controls failed; stopping active capture")
                self.cancel()
                self.gestures.reset()
