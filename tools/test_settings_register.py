"""The settings register must list exactly the STRATA_* settings the engine reads (tools/settings_register.py, terminal/data/settings-register.json).

Fails when
  * the engine reads a setting that is not in the register (add it: python tools/settings_register.py, then set its status);
  * the register lists a setting that no engine code reads, unless its status is "retired" and it names the version in "retired_in";
  * an entry has no status, an unknown status, or a retire-candidate / unsure entry without a note that cites its evidence.

Run:  python -m unittest tools.test_settings_register   (or pytest tools/test_settings_register.py)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import settings_register as sr   # noqa: E402


def _register():
    return json.loads(sr.REGISTER.read_text(encoding="utf-8"))["settings"]


class Qwen4KernelSettings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sites = sr.scan_engine()[0]
        cls.entries = {e["name"]: e for e in _register()}

    def test_removed_experiment_switches_are_not_advertised(self):
        for name in (
            "STRATA_BASINKV_Q8_PREFIX_READ",
            "STRATA_POLY_CUBLAS_WORKSPACE",
            "STRATA_POLY_MTP_SHARE_SNAPSHOTS",
            "STRATA_POLY_PCIE_SWAPS",
            "STRATA_POLY_PREFILL_MASK",
            "STRATA_POLY_QWEN4_DEFER_POOL",
            "STRATA_POLY_QWEN4_EARLY_BELL",
            "STRATA_POLY_QWEN4_HOT_REFILL",
            "STRATA_POLY_QWEN4_IDLE_RETURN",
            "STRATA_POLY_QWEN4_JOIN_RETURN",
            "STRATA_POLY_QWEN4_LATE_RETURN",
            "STRATA_POLY_QWEN4_PROMPT_SHARE",
            "STRATA_POLY_QWEN4_PROMPT_VMM",
            "STRATA_POLY_QWEN4_READY_RETURN",
            "STRATA_POLY_QWEN4_TRIM_RUNS",
            "STRATA_QSA_G8_ORDER",
            "STRATA_QSA_V3_HOT_Q8",
            "STRATA_QSA_V3_SELECTIVE",
            "STRATA_QSA_V3_SELECTIVE_Q8",
        ):
            with self.subTest(name):
                self.assertNotIn(name, self.sites)
                self.assertNotIn(name, self.entries)

    def test_kernel_readers_and_register_agree(self):
        # Backend labels describe the compiled reader sites. A shared reader
        # can still guard a CUDA-only fast path at runtime.
        cuda = ["cuda"]
        shared = ["cuda-hip"]
        both = ["cuda", "cuda-hip"]
        expected = {
            "STRATA_POLY_DF2_PDL": (both, "flag", "rollback", "on"),
            "STRATA_POLY_DF2_EARLY_COMMIT": (both, "flag", "rollback", "on"),
            "STRATA_POLY_ASYNC_RETURN": (shared, "flag", "rollback", "on"),
            "STRATA_POLY_PASS_GRAPHS": (shared, "int", "opt-in", None),
            "STRATA_QWEN4_KERNEL_TABLES": (cuda, "flag", "rollback", "on"),
            "STRATA_POLY_DENSE_TC": (cuda, "flag", "rollback", "on"),
            "STRATA_POLY_DENSE_TC_MIN_N": (cuda, "int", "opt-in", None),
            "STRATA_POLY_GDN_PROMPT": (cuda, "flag", "rollback", "on"),
            "STRATA_QSA_V3": (both, "int", "rollback", None),
            "STRATA_QSA_V3_PROMPT": (cuda, "flag", "opt-in", "off"),
            "STRATA_PLE_CACHE_ROWS": (shared, "int", "opt-in", None),
            "STRATA_QWEN4_PLE_AHEAD": (shared, "flag", "rollback", None),
        }
        for name, spec in expected.items():
            with self.subTest(name):
                self.assertEqual(sorted({site["backend"] for site in self.sites[name]}), spec[0])
                entry = self.entries[name]
                self.assertEqual((entry["backends"], entry["parse"], entry["status"], entry["default_state"]), spec)
        self.assertEqual(self.entries["STRATA_POLY_DENSE_TC_MIN_N"]["code_default"], "128")
        self.assertEqual(self.entries["STRATA_PLE_CACHE_ROWS"]["code_default"], str(1 << 20))


class DraftCacheSettings(unittest.TestCase):
    def test_priority_is_numeric_on_the_shared_cli(self):
        name = "STRATA_DRAFT_CACHE_BOOST"
        sites = sr.scan_engine()[0][name]
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["parse"] for s in sites}, {"float"})
        self.assertEqual(entry["parse"], "float")
        self.assertEqual({s["backend"] for s in sites}, {"cuda-hip", "metal"})
        self.assertEqual(set(entry["backends"]), {"cuda-hip", "metal"})


class SettingsRegister(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = sr.engine_names()
        cls.entries = _register()
        cls.registered = {e["name"] for e in cls.entries}

    def test_engine_reads_nothing_unregistered(self):
        missing = sorted(self.engine - self.registered)
        self.assertEqual(missing, [], "the engine reads settings that are not in terminal/data/settings-register.json "
                                      "(run python tools/settings_register.py and give each a status): " + ", ".join(missing[:20]))

    def test_register_has_no_orphans(self):
        retired = {e["name"] for e in self.entries if e.get("status") == "retired" and e.get("retired_in")}
        orphans = sorted(self.registered - self.engine - retired)
        self.assertEqual(orphans, [], "listed in the register but read by no engine code (remove them, or mark them "
                                      "status=retired with retired_in=<version>): " + ", ".join(orphans[:20]))

    def test_names_are_unique_and_sorted(self):
        names = [e["name"] for e in self.entries]
        self.assertEqual(names, sorted(set(names)))

    def test_every_entry_has_a_valid_status(self):
        bad = [e["name"] for e in self.entries if e.get("status") not in sr.STATUSES]
        self.assertEqual(bad, [], "entries without a valid status: " + ", ".join(bad[:20]))

    def test_judgement_entries_cite_evidence(self):
        bad = [e["name"] for e in self.entries
               if e.get("status") in ("retire-candidate", "unsure", "rollback") and not str(e.get("note", "")).strip()]
        self.assertEqual(bad, [], "retire-candidate, unsure and rollback entries need a note with the evidence: " + ", ".join(bad[:20]))

    def test_retire_candidates_cite_a_file_and_line(self):
        import re
        bad = [e["name"] for e in self.entries
               if e.get("status") == "retire-candidate" and not re.search(r"[\w./\\-]+\.\w+:\d+", str(e.get("note", "")))]
        self.assertEqual(bad, [], "retire-candidate notes must cite file:line: " + ", ".join(bad[:20]))

    def test_retired_entries_name_a_version(self):
        bad = [e["name"] for e in self.entries if e.get("status") == "retired" and not e.get("retired_in")]
        self.assertEqual(bad, [], "retired entries need retired_in: " + ", ".join(bad))

    def test_scan_sees_the_known_shapes(self):
        # guards the scanner itself: a plain getenv, a helper, and an off-switch
        self.assertIn("STRATA_HIPBLASLT_TUNING", self.engine)
        self.assertIn("STRATA_KVA", self.engine)
        self.assertGreater(len(self.engine), 900)


if __name__ == "__main__":
    unittest.main()
