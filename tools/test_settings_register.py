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
    def test_df2_pdl_cuda_opt_in(self):
        name = "STRATA_POLY_DF2_PDL"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_df2_early_commit_cuda_opt_in(self):
        name = "STRATA_POLY_DF2_EARLY_COMMIT"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_pcie_swaps_cuda_opt_in(self):
        name = "STRATA_POLY_PCIE_SWAPS"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_cublas_workspace_cuda_opt_in(self):
        name = "STRATA_POLY_CUBLAS_WORKSPACE"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_pass_graphs_cuda_opt_in(self):
        name = "STRATA_POLY_PASS_GRAPHS"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_defer_pool_cuda_opt_in(self):
        name = "STRATA_POLY_QWEN4_DEFER_POOL"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["parse"], "flag")
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_early_bell_cuda_opt_in(self):
        name = "STRATA_POLY_QWEN4_EARLY_BELL"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["parse"], "int")
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_late_return_cuda_opt_in(self):
        name = "STRATA_POLY_QWEN4_LATE_RETURN"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["parse"], "int")
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qwen4_return_modes_cuda_opt_in(self):
        reads = sr.scan_engine()[0]
        entries = {e["name"]: e for e in _register()}
        for name in ("STRATA_POLY_QWEN4_IDLE_RETURN", "STRATA_POLY_QWEN4_JOIN_RETURN",
                     "STRATA_POLY_QWEN4_READY_RETURN"):
            with self.subTest(name=name):
                self.assertEqual({s["backend"] for s in reads[name]}, {"cuda"})
                entry = entries[name]
                self.assertEqual(entry["backends"], ["cuda"])
                self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qwen4_prefill_mask_cuda_opt_in(self):
        name = "STRATA_POLY_PREFILL_MASK"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qwen4_kernel_tables_cuda_opt_in(self):
        name = "STRATA_QWEN4_KERNEL_TABLES"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["parse"], "int")
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qwen4_prompt_share_cuda_opt_in(self):
        name = "STRATA_POLY_QWEN4_PROMPT_SHARE"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["parse"], "int")
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qwen4_trim_runs_cuda_opt_in(self):
        name = "STRATA_POLY_QWEN4_TRIM_RUNS"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_hot_refill_cuda_opt_in(self):
        name = "STRATA_POLY_QWEN4_HOT_REFILL"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_async_return_cuda_opt_in(self):
        name = "STRATA_POLY_ASYNC_RETURN"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_prompt_vmm_cuda_only(self):
        name = "STRATA_POLY_QWEN4_PROMPT_VMM"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual(entry["default_state"], "off")
        self.assertEqual(entry["parse"], "int")

    def test_dense_tc_cuda_threshold(self):
        sites = sr.scan_engine()[0]
        register = {entry["name"]: entry for entry in _register()}
        for name in ("STRATA_POLY_DENSE_TC", "STRATA_POLY_DENSE_TC_MIN_N"):
            self.assertEqual({site["backend"] for site in sites[name]}, {"cuda"})
            self.assertEqual(register[name]["backends"], ["cuda"])
        self.assertEqual(register["STRATA_POLY_DENSE_TC"]["default_state"], "off")
        self.assertEqual(register["STRATA_POLY_DENSE_TC_MIN_N"]["code_default"], "128")

    def test_sm80_sources_are_cuda_only(self):
        sites = sr.scan_engine()[0]
        register = {entry["name"]: entry for entry in _register()}
        for name in ("STRATA_POLY_GDN_PROMPT", "STRATA_QSA_V3", "STRATA_QSA_V3_PROMPT"):
            with self.subTest(name=name):
                self.assertEqual({site["backend"] for site in sites[name]}, {"cuda"})
                self.assertEqual(register[name]["backends"], ["cuda"])

    def test_horizon_g8_order_is_cuda_opt_in(self):
        name = "STRATA_QSA_G8_ORDER"
        entry = next(r for r in _register() if r["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_q8_prefix_read_opt_in(self):
        name = "STRATA_BASINKV_Q8_PREFIX_READ"
        entry = next(r for r in _register() if r["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda-hip"})
        self.assertEqual(entry["backends"], ["cuda-hip"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qsa_v3_hot_q8_is_cuda_opt_in(self):
        name = "STRATA_QSA_V3_HOT_Q8"
        entry = next(r for r in _register() if r["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qsa_v3_selective_is_cuda_opt_in(self):
        name = "STRATA_QSA_V3_SELECTIVE"
        entry = next(r for r in _register() if r["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qsa_v3_selective_q8_is_cuda_opt_in(self):
        name = "STRATA_QSA_V3_SELECTIVE_Q8"
        entry = next(r for r in _register() if r["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda"})
        self.assertEqual(entry["backends"], ["cuda"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))

    def test_qsa_prompt_is_opt_in(self):
        entry = next(r for r in _register() if r["name"] == "STRATA_QSA_V3_PROMPT")
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))


class BatchMtpSettings(unittest.TestCase):
    def test_share_snapshots(self):
        name = "STRATA_POLY_MTP_SHARE_SNAPSHOTS"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual({s["backend"] for s in sr.scan_engine()[0][name]}, {"cuda", "metal"})
        self.assertEqual(entry["backends"], ["cuda", "metal"])
        self.assertEqual((entry["status"], entry["default_state"]), ("opt-in", "off"))


class DirectPleSettings(unittest.TestCase):
    def test_row_cache_limit(self):
        name = "STRATA_PLE_CACHE_ROWS"
        entry = next(e for e in _register() if e["name"] == name)
        self.assertEqual(entry["backends"], ["cuda", "metal"])
        self.assertEqual((entry["parse"], entry["code_default"]), ("int", "65536"))
        self.assertEqual({(s["backend"], s["parse"]) for s in sr.scan_engine()[0][name]},
                         {("cuda", "int"), ("metal", "int")})

    def test_prefetch_on_cuda_and_metal(self):
        sites = sr.scan_engine()[0]["STRATA_QWEN4_PLE_AHEAD"]
        self.assertEqual({site["backend"] for site in sites}, {"cuda", "metal"})
        entry = next(e for e in _register() if e["name"] == "STRATA_QWEN4_PLE_AHEAD")
        self.assertEqual(entry["backends"], ["cuda", "metal"])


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
