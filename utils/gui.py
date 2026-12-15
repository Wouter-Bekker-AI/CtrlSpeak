"""Stable GUI import path for the Qt Quick presentation owner."""
import sys
from utils import qt_gui as _qt_gui
sys.modules[__name__] = _qt_gui
