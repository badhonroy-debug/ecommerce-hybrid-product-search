"""Shared fixtures.

Two autouse guards keep the default test run hermetic:
* ``_block_network``: any socket connection or DNS lookup to a non-localhost host raises
  ``NetworkBlockedError`` (tests marked ``model`` or ``live`` are exempt).
* ``_isolate_env``: removes every ShopSearch setting from the environment and runs the test
  in a temp cwd, so the developer's real ``.env`` (and API key) is never read by tests.
"""

from __future__ import annotations

import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from shopsearch.config import Settings
from shopsearch.data.generator import generate_catalog
from shopsearch.data.golden import GoldenBuild, generate_golden, load_handwritten
from shopsearch.models import Product

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDWRITTEN_PATH = REPO_ROOT / "data" / "golden_handwritten.yaml"
DEFAULT_SIZE = 1500
DEFAULT_SEED = 42
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})  # noqa: S104


class NetworkBlockedError(RuntimeError):
    """Raised when a default (offline) test tries to reach the network."""


def _host_of(address: Any) -> str | None:
    if isinstance(address, tuple) and address:
        return str(address[0])
    return None  # AF_UNIX paths, etc.


def _is_local(host: str | None) -> bool:
    return host is None or host in _LOCAL_HOSTS or host.startswith("127.")


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("model") or request.node.get_closest_marker("live"):
        return

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if not _is_local(_host_of(address)):
            raise NetworkBlockedError(f"network access blocked in tests: {address!r}")
        real_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if not _is_local(_host_of(address)):
            raise NetworkBlockedError(f"network access blocked in tests: {address!r}")
        return real_connect_ex(self, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host is not None and not _is_local(str(host)):
            raise NetworkBlockedError(f"DNS lookup blocked in tests: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


@pytest.fixture(autouse=True)
def _fake_embedder_in_factory(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default tests never build a real fastembed model, even via factory.py (CLI paths)."""
    if request.node.get_closest_marker("model") or request.node.get_closest_marker("live"):
        return
    from tests.fakes import FakeEmbedder, FakeReranker

    def fake_build_embedder(settings: Settings) -> FakeEmbedder:
        return FakeEmbedder(dim=settings.embedding_dim, query_prefix=settings.embed_query_prefix)

    def fake_build_local_reranker(settings: Settings) -> FakeReranker:
        return FakeReranker("local")

    monkeypatch.setattr("shopsearch.factory.build_embedder", fake_build_embedder)
    monkeypatch.setattr("shopsearch.factory.build_local_reranker", fake_build_local_reranker)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)


@pytest.fixture
def model_cache(tmp_path: Path) -> Path:
    path = tmp_path / "fastembed-cache"
    path.mkdir()
    return path


@pytest.fixture
def make_settings(tmp_path: Path, model_cache: Path) -> Callable[..., Settings]:
    """Settings with temp paths and no .env file; pass overrides as kwargs."""

    def factory(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "catalog_path": tmp_path / "data" / "catalog.jsonl",
            "golden_path": tmp_path / "data" / "golden_queries.jsonl",
            "golden_handwritten_path": HANDWRITTEN_PATH,
            "probes_path": REPO_ROOT / "data" / "probe_queries.yaml",
            "index_dir": tmp_path / "indexes",
            "fastembed_cache_path": model_cache,
        }
        values.update(overrides)
        return Settings(_env_file=None, **values)

    return factory


@pytest.fixture
def settings(make_settings: Callable[..., Settings]) -> Settings:
    return make_settings()


@pytest.fixture(scope="session")
def default_products() -> list[Product]:
    """The default catalog (size 1500, seed 42), built in memory once per test session."""
    return generate_catalog(DEFAULT_SIZE, DEFAULT_SEED)


@pytest.fixture(scope="session")
def default_golden(default_products: list[Product]) -> GoldenBuild:
    return generate_golden(default_products, DEFAULT_SEED, load_handwritten(HANDWRITTEN_PATH))
