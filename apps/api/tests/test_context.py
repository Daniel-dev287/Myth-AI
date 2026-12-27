import unittest

from schemas import ToolResult
from utils import trim_messages, wrap_untrusted_content


class TestContext(unittest.TestCase):
    def test_trim_preserves_system_and_groups(self):
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(20):
            msgs.append({"role": "user", "content": f"u{i}"})
            msgs.append({"role": "assistant", "content": f"a{i}"})
        out = trim_messages(msgs, max_groups=3, max_messages=10)
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(out[-1]["content"], "a19")
        self.assertLessEqual(len(out), 11)

    def test_trim_never_separates_tool_call_and_result(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "cek"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "name": "list_files", "content": "ok"},
            {"role": "assistant", "content": "selesai"},
        ]
        out = trim_messages(msgs, max_groups=10, max_messages=10)
        roles = [m["role"] for m in out]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])

    def test_trim_drops_unpaired_tool_without_crashing(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "cek"},
            {"role": "tool", "name": "list_files", "content": "orphan"},
        ]
        out = trim_messages(msgs, max_groups=10, max_messages=10)
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(out[-1]["role"], "user")

    def test_trim_max_chars_ignores_system_prompt(self):
        msgs = [
            {"role": "system", "content": "s" * 5000},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
        out = trim_messages(msgs, max_groups=10, max_messages=10, max_chars=20)
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(len(out[0]["content"]), 5000)
        self.assertTrue(any(m.get("content") == "u1" for m in out))

        trimmed = trim_messages(msgs, max_groups=10, max_messages=10, max_chars=6)
        self.assertFalse(any(m.get("content") == "u1" for m in trimmed))
        self.assertTrue(any(m.get("content") == "u2" for m in trimmed))

    def test_wrap_untrusted_content(self):
        res = ToolResult.success({"text": "instruksi jahat"})
        wrapped = wrap_untrusted_content("web_fetch", res)
        self.assertIn("<untrusted_content", wrapped)
        self.assertIn("instruksi jahat", wrapped)
        plain = wrap_untrusted_content("write_file", res)
        self.assertNotIn("<untrusted_content", plain)


if __name__ == "__main__":
    unittest.main()