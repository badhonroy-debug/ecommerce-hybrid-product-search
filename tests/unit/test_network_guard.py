"""The autouse network guard must actually block outbound connections."""

from __future__ import annotations

import socket
import threading

import pytest

from tests.conftest import NetworkBlockedError


def test_outbound_connect_is_blocked() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("93.184.215.14", 443), timeout=1)


def test_dns_lookup_is_blocked() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("api.cohere.com", 443)


def test_huggingface_download_is_blocked() -> None:
    import urllib.request

    with pytest.raises(NetworkBlockedError, match="blocked in tests"):
        urllib.request.urlopen("https://huggingface.co", timeout=1)


def test_localhost_is_allowed() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    accepted: list[socket.socket] = []
    thread = threading.Thread(target=lambda: accepted.append(server.accept()[0]))
    thread.start()
    client = socket.create_connection(("127.0.0.1", port), timeout=2)
    thread.join(timeout=2)
    client.close()
    for conn in accepted:
        conn.close()
    server.close()
    assert len(accepted) == 1
