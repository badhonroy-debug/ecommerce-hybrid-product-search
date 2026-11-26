from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from shopsearch import __version__, cli
from shopsearch.errors import ConfigError, IndexMissingError, ModelLoadError
from tests.conftest import HANDWRITTEN_PATH

runner = CliRunner()


def test_help_runs() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "Hybrid product search" in result.output


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_generate_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_cache: Path
) -> None:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(model_cache))
    monkeypatch.setenv("CATALOG_PATH", str(tmp_path / "out" / "catalog.jsonl"))
    monkeypatch.setenv("GOLDEN_PATH", str(tmp_path / "out" / "golden.jsonl"))
    monkeypatch.setenv("GOLDEN_HANDWRITTEN_PATH", str(HANDWRITTEN_PATH))
    result = runner.invoke(cli.app, ["generate", "--size", "40", "--seed", "3"])
    assert result.exit_code == 0, result.output
    assert "Wrote 40 products" in result.output
    assert "Golden queries" in result.output
    assert "were skipped" in result.output  # tiny catalog can't satisfy every hand-written rule
    assert (tmp_path / "out" / "catalog.jsonl").is_file()
    assert (tmp_path / "out" / "golden.jsonl").is_file()


def test_generate_without_cache_path_is_a_config_error() -> None:
    result = runner.invoke(cli.app, ["generate", "--size", "5"])
    assert isinstance(result.exception, ConfigError)
    assert result.exception.exit_code == 1


@pytest.mark.parametrize(("error", "code"), [(IndexMissingError, 1), (ModelLoadError, 2)])
def test_main_maps_app_errors_to_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[IndexMissingError | ModelLoadError],
    code: int,
) -> None:
    def boom() -> None:
        raise error("something failed", hint="try this")

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == code
    err = capsys.readouterr().err
    assert error.code in err
    assert "try this" in err
    assert "Traceback" not in err


def test_main_hides_tracebacks_for_unexpected_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom() -> None:
        raise ValueError("kaput")

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "kaput" in err
    assert "Traceback" not in err


def test_golden_probes_command(monkeypatch: pytest.MonkeyPatch, model_cache: Path) -> None:
    repo = HANDWRITTEN_PATH.parent
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(model_cache))
    monkeypatch.setenv("CATALOG_PATH", str(repo / "catalog.jsonl"))
    monkeypatch.setenv("GOLDEN_PATH", str(repo / "golden_queries.jsonl"))
    monkeypatch.setenv("PROBES_PATH", str(repo / "probe_queries.yaml"))
    result = runner.invoke(cli.app, ["golden", "probes"])
    assert result.exit_code == 0, result.output
    assert "42 probes" in result.output
    assert "0 error(s)" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [(["eval", "--split", "x"], "--split must be dev or test"),
     (["eval", "--config", "y"], "--config must be final or shipped")],
)  # fmt: skip
def test_eval_option_validation(
    monkeypatch: pytest.MonkeyPatch, model_cache: Path, args: list[str], message: str
) -> None:
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(model_cache))
    result = runner.invoke(cli.app, args)
    assert result.exit_code != 0
    assert message in result.output
