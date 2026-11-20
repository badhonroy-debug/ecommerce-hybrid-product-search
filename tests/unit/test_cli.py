from __future__ import annotations

import pytest
from typer.testing import CliRunner

from shopsearch import __version__, cli
from shopsearch.errors import IndexMissingError, ModelLoadError

runner = CliRunner()


def test_help_runs() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "Hybrid product search" in result.output


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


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
