import mysql.connector
from mysql.connector import Error

import db_tools


class _FakePool:
    def __init__(self, exc):
        self.exc = exc

    def get_connection(self):
        raise self.exc


def test_get_connection_falls_back_to_direct_when_pool_exhausted(monkeypatch):
    pool_error = Error("Failed getting connection; pool exhausted")
    direct = object()
    monkeypatch.setattr(db_tools, "_get_pool", lambda: _FakePool(pool_error))
    monkeypatch.setattr(mysql.connector, "connect", lambda **kwargs: direct)

    assert db_tools.get_connection() is direct


def test_get_connection_returns_none_when_direct_fails(monkeypatch):
    pool_error = Error("Failed getting connection; pool exhausted")

    def fail(**kwargs):
        raise Error("server mati")

    monkeypatch.setattr(db_tools, "_get_pool", lambda: _FakePool(pool_error))
    monkeypatch.setattr(mysql.connector, "connect", fail)

    assert db_tools.get_connection() is None


def test_close_always_closes_even_when_not_connected():
    closed = {"cursor": False, "conn": False}

    class _Cursor:
        def close(self):
            closed["cursor"] = True

    class _Conn:
        def is_connected(self):
            return False

        def close(self):
            closed["conn"] = True

    db_tools._close(_Conn(), _Cursor())

    assert closed == {"cursor": True, "conn": True}
