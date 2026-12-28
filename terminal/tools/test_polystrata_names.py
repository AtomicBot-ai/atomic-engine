"""Installer and web display names must leave upstream and integration names intact."""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import polystrata_names as N  # noqa: E402


class Names(unittest.TestCase):
    def test_examples(self):
        for text in ("https://github.com/Niko1221/Strata/releases", "the Strata project", "PolyStrata-data",
                     "simplexai-labs/PolyStrata", "X-Strata-Progress", "Strata-Paper.pdf", "PolyStrata.exe",
                     r"%APPDATA%\PolyStrata\settings.json", "strata-poly", "strata", "maya-ds4", "polystrata.py"):
            self.assertEqual(N.rename(text), text)
        for text in ("Run Strata", "Run PolyStrata", "Run atomic-engine"):
            self.assertEqual(N.rename(text), "Run atomic-engine")

    def test_nothing_is_left_to_rename(self):
        files = io.StringIO()
        with mock.patch.object(sys, "argv", ["polystrata_names.py", "--check"]), \
                contextlib.redirect_stdout(files), contextlib.redirect_stderr(io.StringIO()):
            left = N.main()
        self.assertEqual(left, 0, files.getvalue())


if __name__ == "__main__":
    unittest.main()
