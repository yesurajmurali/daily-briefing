"""Process-wide network tweak: try IPv4 before IPv6.

Python's blocking clients (httpx, httplib2, requests) try addresses one after
another. On hosts that resolve IPv6 but cannot route it, every new connection
waits for a full connect timeout per IPv6 address. IPv6 stays as a fallback.
"""

from __future__ import annotations

import socket

_original_getaddrinfo = socket.getaddrinfo


def _ipv4_first(*args, **kwargs):
    # sorted() is stable: the resolver's order is kept within each family.
    return sorted(_original_getaddrinfo(*args, **kwargs), key=lambda info: info[0] != socket.AF_INET)


def prefer_ipv4() -> None:
    socket.getaddrinfo = _ipv4_first
