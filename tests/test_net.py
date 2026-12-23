from __future__ import annotations

import socket

from dailybriefing import net


def test_ipv4_first_keeps_ipv6_as_fallback(monkeypatch):
    v6a, v6b, v4a, v4b = [(fam, socket.SOCK_STREAM, 6, "", (ip, 443)) for fam, ip in (
        (socket.AF_INET6, "2001:db8::1"), (socket.AF_INET6, "2001:db8::2"),
        (socket.AF_INET, "192.0.2.1"), (socket.AF_INET, "192.0.2.2"))]
    monkeypatch.setattr(net, "_original_getaddrinfo", lambda *a, **k: [v6a, v4a, v6b, v4b])
    monkeypatch.setattr(socket, "getaddrinfo", socket.getaddrinfo)  # restored after the test
    net.prefer_ipv4()
    assert socket.getaddrinfo("example.org", 443) == [v4a, v4b, v6a, v6b]
