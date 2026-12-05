from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rt_agent.services import LocalTools


class LocalToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "alpha.txt").write_text("hello alpha", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "beta.txt").write_text("beta", encoding="utf-8")
        self.tools = LocalTools(cwd=self.root, command_timeout=5)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_list_directory(self) -> None:
        output = self.tools.execute("list_directory", {"path": "."})
        self.assertIn("alpha.txt", output)
        self.assertIn("sub/", output)

    def test_read_file(self) -> None:
        self.assertEqual(self.tools.execute("read_file", {"path": "alpha.txt"}), "hello alpha")

    def test_read_missing_file(self) -> None:
        output = self.tools.execute("read_file", {"path": "missing.txt"})
        self.assertTrue(output.startswith("ERROR:"))

    def test_run_command(self) -> None:
        output = self.tools.execute("run_command", {"command": "printf ok"})
        self.assertIn("exit=0", output)
        self.assertIn("ok", output)

    def test_command_can_be_disabled(self) -> None:
        tools = LocalTools(cwd=self.root, allow_command=False)
        output = tools.execute("run_command", {"command": "echo nope"})
        self.assertIn("禁用", output)

    def test_unknown_tool(self) -> None:
        output = self.tools.execute("nope", {})
        self.assertIn("未知工具", output)

    def test_get_current_time(self) -> None:
        output = self.tools.execute("get_current_time", {})
        self.assertRegex(output, r"\d{4}-\d{2}-\d{2}")

    def test_schemas_include_command_toggle(self) -> None:
        names = [tool["function"]["name"] for tool in self.tools.schemas()]
        self.assertIn("list_directory", names)
        self.assertIn("run_command", names)
        disabled = LocalTools(cwd=self.root, allow_command=False)
        names = [tool["function"]["name"] for tool in disabled.schemas()]
        self.assertNotIn("run_command", names)


if __name__ == "__main__":
    unittest.main()
