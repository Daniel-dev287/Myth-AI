import unittest
from unittest.mock import MagicMock, patch

import db_tools


class FakeCursor:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.executed = []
        self.lastrowid = 1

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def close(self):
        pass


class FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = False
        self.rolled_back = False

    def cursor(self, dictionary=False):
        return self._cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def is_connected(self):
        return True

    def close(self):
        pass


class TestMemory(unittest.TestCase):
    def test_db_unavailable_visible(self):
        with patch("db_tools.get_connection", return_value=None):
            res = db_tools.save_message(1, "user", "halo")
            self.assertFalse(res.ok)
            self.assertIn("MySQL", res.error)

    def test_save_message_inserts_conversation_id(self):
        cur = FakeCursor()
        conn = FakeConn(cur)
        with patch("db_tools.get_connection", return_value=conn):
            res = db_tools.save_message(7, "user", "halo")
            self.assertTrue(res.ok)
            sql, params = cur.executed[0]
            self.assertIn("conversation_id", sql)
            self.assertEqual(params[0], 7)

    def test_search_uses_instr_literal(self):
        cur = FakeCursor(rows=[])
        conn = FakeConn(cur)
        with patch("db_tools.get_connection", return_value=conn):
            res = db_tools.search_chat_history("50%_x", conversation_id=3)
            self.assertTrue(res.ok)
            sql, params = cur.executed[0]
            self.assertIn("INSTR(content", sql)
            self.assertNotIn("LIKE", sql)
            self.assertEqual(params[1], "50%_x")

    def test_clear_history_targets_conversation_only(self):
        cur = FakeCursor()
        conn = FakeConn(cur)
        with patch("db_tools.get_connection", return_value=conn):
            res = db_tools.clear_conversation_history(9)
            self.assertTrue(res.ok)
            sql, params = cur.executed[0]
            self.assertIn("DELETE FROM messages", sql)
            self.assertIn("conversation_id = %s", sql)
            self.assertEqual(params, (9,))

    def test_memory_has_provenance(self):
        cur = FakeCursor()
        conn = FakeConn(cur)
        with patch("db_tools.get_connection", return_value=conn):
            res = db_tools.save_memory(1, "fakta", kind="fact", confidence=0.9, source_message_id=42)
            self.assertTrue(res.ok)
            sql, params = cur.executed[0]
            self.assertIn("source_message_id", sql)
            self.assertEqual(params[4], 42)


if __name__ == "__main__":
    unittest.main()