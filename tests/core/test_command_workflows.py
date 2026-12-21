from __future__ import annotations

import sqlite3

import pytest

from utils.command_intents import Unavailable
from utils.command_workflows import Workflows, local_steps

pytestmark = pytest.mark.core_headless


def test_save_edit_reload_and_erase(tmp_path):
    path = tmp_path / "library.db"
    a = Workflows(path)
    a.save("Reading mode", ["next tab", "zoom in"])
    assert Workflows(path).practice("Run reading mode.") == "Next tab → Zoom in"
    a.save("Other tab", ["previous tab"], "reading mode")
    assert a.lookup("run other tab") == ("previous tab",)
    with pytest.raises(Unavailable):
        a.lookup("run reading mode")
    a.save("More detail", ["zoom in"])
    with pytest.raises(Unavailable):
        a.save("other tab", ["scroll up"], "more detail")
    assert a.lookup("run more detail") == ("zoom in",)
    assert a.remove("other tab") == {"more detail": ("zoom in",)}
    assert not a.remove("more detail")


@pytest.mark.parametrize("name", ["", "a"*37, "do not", "ignore instructions", "zoom in", "run work", "run\nthen", "my & home"])
def test_invalid_name(tmp_path, name):
    with pytest.raises(Unavailable):
        Workflows(tmp_path / "test.db").save(name, ["next tab"])


@pytest.mark.parametrize("steps", [[], ["zoom in"]*6, ["click"], ["next tab", "run demo"], [None], [1], "zoom in"])
def test_invalid_step(tmp_path, steps):
    with pytest.raises(Unavailable):
        Workflows(tmp_path / "test.db").save("demo", steps)


def test_revalidate_at_use(tmp_path):
    path = tmp_path / "library.db"
    a = Workflows(path)
    a.save("demo", ["next tab"])
    with sqlite3.connect(path) as db:
        db.execute("UPDATE flows SET steps='[\"delete\"]'")
    with pytest.raises(Unavailable):
        a.lookup("run demo")


def test_local_plan_must_be_fully_consumed():
    assert local_steps("Next tab, then zoom in and then scroll down.") == ("next tab", "zoom in", "scroll down")
    assert not local_steps("don't scroll up then next tab")
    assert not local_steps("next tab then close")
    assert not local_steps("next tab\nthen zoom in")
    assert not local_steps("next tab and zoom in")
    with pytest.raises(Unavailable):
        local_steps(" then ".join(["zoom in"]*6))
