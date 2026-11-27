import json

import pytest
from sqlalchemy import inspect

from retail_forecast import cli, db

COMMANDS = ["download", "synth", "prepare", "backtest", "error-analysis", "simulate", "bootstrap",
            "release-day", "daily", "tick", "retrain", "init-db", "serve", "export-snapshot"]


def test_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for c in COMMANDS:
        assert c in out


@pytest.mark.parametrize("cmd", COMMANDS)
def test_subcommand_help(cmd, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "--help"])
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_options_parse():
    p = cli.build_parser()
    a = p.parse_args(["tick", "--days", "5"])
    assert a.days == 5 and a.func is cli.cmd_tick
    assert p.parse_args(["retrain", "--force"]).force is True
    assert p.parse_args(["retrain"]).force is False
    a = p.parse_args(["synth", "--days", "400", "--items-per-dept", "2", "--stores", "CA_1"])
    assert (a.days, a.items_per_dept, a.stores) == (400, 2, "CA_1")


def test_init_db_synth_prepare_release(cfg, capsys):
    assert cli.main(["init-db"]) == 0
    assert inspect(db.get_engine(cfg.database_url)).has_table("forecasts")
    capsys.readouterr()
    assert cli.main(["synth", "--days", "300", "--items-per-dept", "1", "--stores", "CA_1,TX_1"]) == 0
    assert (cfg.paths.m5_dir / "calendar.csv").exists()
    assert cli.main(["prepare"]) == 0
    capsys.readouterr()
    assert cli.main(["release-day"]) == 0
    out = json.loads(capsys.readouterr().out)
    from retail_forecast.data.store import load_state
    state = load_state(cfg)
    assert out["released"] == state["history_end"] + 1 == state["last_released"]


def test_pipeline_lock_serialises(cfg, tmp_path):
    import threading
    import time as _t
    order = []

    def hold(tag):
        with cli._pipeline_lock(cfg):
            order.append(f"{tag}-in")
            _t.sleep(0.2)
            order.append(f"{tag}-out")
    a = threading.Thread(target=hold, args=("a",))
    a.start()
    _t.sleep(0.05)
    hold("b")
    a.join()
    assert order == ["a-in", "a-out", "b-in", "b-out"]
    assert "tick" in cli.LOCKED_COMMANDS and "backtest" not in cli.LOCKED_COMMANDS


def test_lazy_imports_resolve():
    """Every ``from .x import y`` inside a command handler must exist (they only run on use)."""
    import ast
    import importlib
    import inspect as _inspect
    tree = ast.parse(_inspect.getsource(cli))
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            mod = importlib.import_module(f"retail_forecast.{node.module}" if node.module
                                          else "retail_forecast")
            for alias in node.names:
                assert hasattr(mod, alias.name) or importlib.util.find_spec(
                    f"{mod.__name__}.{alias.name}"), f"{node.module}.{alias.name}"
                checked += 1
    assert checked > 20
