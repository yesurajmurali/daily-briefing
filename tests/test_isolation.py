"""The guards in conftest.py: a test run must not reach real accounts."""

import os
import socket

import pytest


def test_dotenv_is_not_loaded(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("YT_CLIENT_ID=real", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    from dotenv import load_dotenv

    load_dotenv(tmp_path / ".env")
    assert "YT_CLIENT_ID" not in os.environ


def test_network_is_blocked():
    with socket.socket() as s, pytest.raises(AssertionError, match="tried to connect"):
        s.connect(("192.0.2.1", 443))
