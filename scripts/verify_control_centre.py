"""Exercise actual Tk mapping and update controls without using the installed app."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import logging
import os
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_capture_layout(owner, root, image_path):
    """Exercise real notebook/viewport events and widgets without starting dictation."""
    owner.ms_notebook.select(owner.ms_page_tabs["Capture"])
    for logical_width, expected_columns in ((1120, 3), (760, 1), (1120, 3)):
        scale = owner._capture_scale
        owner.window.geometry(f"{round(logical_width * scale)}x{round(690 * scale)}")
        root.update()
        tiles = [tile for tile, _ in owner.ms_mode_tiles]
        assert len({tile.grid_info()["column"] for tile in tiles}) == expected_columns
        assert all(tile.winfo_ismapped() for tile in tiles)
        assert owner.ms_page_canvases["Capture"].xview() == (0., 1.)
    assert not owner.ms_session_actions.winfo_manager()
    assert not owner.ms_held_panel.winfo_manager()
    assert owner.ms_shortcut_vars["hands_free"].get() == "Double-tap Right Ctrl"
    if image_path:
        # Capture this isolated Tk client window only, never the user's desktop.
        from PIL import ImageGrab
        ImageGrab.grab(window=owner.window.winfo_id()).save(image_path)
    owner.ms_preferences_toggle.invoke()
    root.update()
    assert owner.ms_capture_preferences.winfo_ismapped()
    owner.ms_preferences_toggle.invoke()
    assert not owner.ms_capture_preferences.winfo_manager()

    # A real panel poll, but no recording, clipboard writes or key injection.
    with patch("utils.midnight_signal_ui.read_dictation_status", return_value={
        "mode": "live", "active": True, "muted": True, "pending_count": 1,
    }):
        owner.window.after_cancel(owner._shell_poll_job)
        owner._poll_midnight_state()
        assert owner.ms_held_panel.winfo_manager() and owner.ms_session_actions.winfo_manager()
        assert owner.ms_dbfs_var.get() == "MUTED" and owner.ms_live_btn.instate(["disabled"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-image", type=Path, help="Optional Windows-only image of the isolated Capture page")
    args = parser.parse_args()
    if args.capture_image and sys.platform != "win32":
        parser.error("--capture-image requires Windows")
    with tempfile.TemporaryDirectory(prefix="ctrlspeak-control-centre-") as folder:
        os.environ["APPDATA"] = os.environ["XDG_CONFIG_HOME"] = folder
        import tkinter as tk
        from tkinter import ttk
        from utils import gui
        from utils.config_paths import load_settings
        from utils.update_manager import UpdateEvent

        load_settings()
        gui.ensure_management_ui_thread()
        root = gui.tk_root
        constructed, mapped, raised = [], [], []
        original_toplevel = tk.Toplevel

        class ObservedToplevel(original_toplevel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                constructed.append(self)

            def deiconify(self):
                raised.append(self)
                return super().deiconify()

        def on_map(event):
            if isinstance(event.widget, original_toplevel):
                mapped.append(event.widget)

        root.bind_all("<Map>", on_map, add="+")
        icon = SimpleNamespace(title="QA", update_menu=lambda: None)
        try:
            with (
                patch.object(tk, "Toplevel", ObservedToplevel),
                patch.object(gui, "classify_runtime", return_value="packaged_user_writable"),
                patch.object(gui, "list_input_audio_devices", return_value=[]),
                patch.object(gui.ManagementWindow, "_refresh_gateway_capabilities"),
                patch.object(gui.ManagementWindow, "_refresh_corrections"),
            ):
                for opening in range(2):
                    constructed.clear()
                    mapped.clear()
                    raised.clear()
                    gui._show_management_page(icon, "Updates")
                    owner = gui.management_window
                    root.update()
                    assert owner.window.winfo_ismapped()
                    assert constructed == [owner.window]
                    assert mapped == [owner.window] and raised == [owner.window]
                    assert owner.install_update_btn.instate(["disabled"])
                    assert owner.view_release_btn.instate(["disabled"])

                    release = SimpleNamespace(version="9.0.0")
                    owner._apply_update_event(UpdateEvent(1, "available", "Verified update", release=release))
                    assert owner.install_update_btn.instate(["!disabled"])
                    assert owner.view_release_btn.instate(["!disabled"])
                    owner._apply_update_event(UpdateEvent(2, "checking", "Checking…"))
                    owner._apply_update_event(UpdateEvent(1, "available", "Stale", release=release))
                    assert owner._update_event.state == "checking"
                    assert owner.install_update_btn.instate(["disabled"])
                    owner._apply_update_event(UpdateEvent(2, "failed", "Check failed"))
                    assert owner.install_update_btn.instate(["disabled"])
                    assert owner.view_release_btn.instate(["disabled"])
                    assert owner._update_release is None

                    updates = owner.ms_pages["Updates"]
                    assert owner.check_update_btn.master is not owner.view_release_btn.master
                    entry = ttk.Entry(updates)
                    assert owner._scroll_management_key(SimpleNamespace(widget=entry, keysym="Home")) is None
                    entry.destroy()
                    assert owner._scroll_management_key(SimpleNamespace(widget=updates, keysym="End")) == "break"
                    assert not hasattr(owner, "ms_rollback_btn")
                    owner._set_output_language_selection(("en",))
                    assert owner._selected_output_languages() == ("en",)
                    assert owner.audio_device_combo.cget("values")
                    assert owner.audio_device_status.get()
                    check_capture_layout(owner, root, args.capture_image if opening == 0 else None)
                    owner.close()
                    root.update()
            print("Native Tk: single window, reopen, update controls, keyboard navigation, responsive Capture and muted-session actions passed.")
        finally:
            gui._teardown_management_ui()
            logging.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
