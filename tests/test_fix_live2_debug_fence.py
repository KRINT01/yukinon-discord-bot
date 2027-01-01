"""Live-test regression: a code fence in a previewed answer closed the !debug last block early."""
import unittest

import _support  # noqa: F401

import config

FENCE = "`" * 3


class DebugTraceFence(unittest.TestCase):
    def test_fence_in_a_preview_stays_inside_the_block(self):
        config.begin_turn_trace(987654, "write code", kind="code")
        config.debug_log("llm", "Answer", "done", preview=f"{FENCE}python def add(a, b): return a + b {FENCE}")
        reply, file_text, _ = config.handle_debug_command_args("last full", 987654)
        self.assertIsNone(file_text)
        self.assertIn("def add", reply)
        self.assertEqual(reply.count(FENCE), 2, reply)


if __name__ == "__main__":
    unittest.main()
