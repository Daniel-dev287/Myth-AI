import unittest
from unittest.mock import patch

import agent

class TestAgentInput(unittest.TestCase):
    def test_read_multiline_joins_until_triple_quote(self):
        lines = ["1. baris satu", "2. baris dua", '"""']
        with patch("builtins.input", side_effect=lambda prompt="": lines.pop(0)):
            text = agent._read_multiline()
        self.assertEqual(text, "1. baris satu\n2. baris dua")

    def test_read_multiline_with_first_line_and_dot_marker(self):
        lines = ["lanjutan", "."]
        with patch("builtins.input", side_effect=lambda prompt="": lines.pop(0)):
            text = agent._read_multiline("awal")
        self.assertEqual(text, "awal\nlanjutan")

    def test_read_continuation_merges_backslash_lines(self):
        lines = ["baris kedua \\", "baris ketiga"]
        with patch("builtins.input", side_effect=lambda prompt="": lines.pop(0)):
            text = agent._read_continuation("baris pertama \\")
        self.assertEqual(text, "baris pertama\nbaris kedua\nbaris ketiga")

if __name__ == "__main__":
    unittest.main()
