"""The Monitor reports the same bottleneck signals on /metrics and /status."""
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import unittest
import urllib.request

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, diagnose_bottleneck, serve

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


class DiagnoseBottleneckTests(unittest.TestCase):
    def test_unloaded_takes_highest_precedence(self):
        d = diagnose_bottleneck(
            {"state": "unloaded", "queued": 3},
            {"swap_used": 8 * GIB, "ram_used": 31 * GIB, "ram_total": 32 * GIB, "memory_pressure": "critical"},
        )
        self.assertEqual(d["code"], "unloaded")
        self.assertEqual(d["severity"], "ok")
        self.assertIn("unloaded", d["summary"].lower())
        self.assertEqual(d["details"]["queued"], 3)

    def test_swap_pressure_critical_active_and_idle(self):
        hw_crit_pressure = {"swap_used": 1 * GIB, "ram_used": 28 * GIB, "ram_total": 32 * GIB, "memory_pressure": "critical"}
        d_act = diagnose_bottleneck({"state": "generating", "tok_s": 12.0}, hw_crit_pressure)
        self.assertEqual((d_act["code"], d_act["severity"]), ("swap_pressure", "critical"))
        self.assertIn("concurrency", d_act["summary"].lower())

        d_idle = diagnose_bottleneck({"state": "idle"}, hw_crit_pressure)
        self.assertEqual((d_idle["code"], d_idle["severity"]), ("swap_pressure", "warn"))

        # Swap >= 4 GiB and RAM >= 85% triggers critical even without OS pressure signal
        hw_swap_ram = {"swap_used": 4 * GIB, "ram_used": 28 * GIB, "ram_total": 32 * GIB, "memory_pressure": None}
        d_sr_act = diagnose_bottleneck({"state": "reading", "prompt_tokens": 500}, hw_swap_ram)
        self.assertEqual((d_sr_act["code"], d_sr_act["severity"]), ("swap_pressure", "critical"))
        d_sr_idle = diagnose_bottleneck({"state": "idle"}, hw_swap_ram)
        self.assertEqual((d_sr_idle["code"], d_sr_idle["severity"]), ("swap_pressure", "warn"))

    def test_swap_pressure_warn_and_upgrades(self):
        # Idle with mild swap (normal pressure) does NOT alarm
        hw_mild = {"swap_used": int(2.5 * GIB), "ram_used": int(26.5 * GIB), "ram_total": 32 * GIB, "memory_pressure": "normal"}
        self.assertEqual(diagnose_bottleneck({"state": "idle"}, hw_mild)["code"], "idle")

        # Idle with OS warn pressure DOES alarm as warn
        hw_os_warn = {"swap_used": int(0.5 * GIB), "ram_used": 20 * GIB, "ram_total": 32 * GIB, "memory_pressure": "warn"}
        d_os = diagnose_bottleneck({"state": "idle"}, hw_os_warn)
        self.assertEqual((d_os["code"], d_os["severity"]), ("swap_pressure", "warn"))

        # Active with mild swap + RAM >= 80%: warn
        d_act = diagnose_bottleneck({"state": "generating", "tok_s": 15.0}, hw_mild)
        self.assertEqual((d_act["code"], d_act["severity"]), ("swap_pressure", "warn"))

        # Active with mild swap + RAM unknown (None): warn
        hw_no_ram = {"swap_used": int(2.5 * GIB)}
        d_noram = diagnose_bottleneck({"state": "generating", "tok_s": 15.0}, hw_no_ram)
        self.assertEqual((d_noram["code"], d_noram["severity"]), ("swap_pressure", "warn"))

        # Upgraded to critical when active + disk_read >= 100 MB/s
        d_disk = diagnose_bottleneck({"state": "reading", "prefill_tok_s_mean": 80.0},
                                     {**hw_mild, "disk_read_mb": 120.0})
        self.assertEqual((d_disk["code"], d_disk["severity"]), ("swap_pressure", "critical"))

        # Upgraded to critical when generating + tok_s < 6.0
        d_slow = diagnose_bottleneck({"state": "generating", "tok_s": 4.2}, hw_mild)
        self.assertEqual((d_slow["code"], d_slow["severity"]), ("swap_pressure", "critical"))

        # High swap but low RAM (< 80%) and normal pressure: not swap_pressure
        hw_low_ram = {"swap_used": 5 * GIB, "ram_used": 16 * GIB, "ram_total": 32 * GIB, "memory_pressure": "normal"}
        self.assertEqual(diagnose_bottleneck({"state": "generating", "tok_s": 25.0}, hw_low_ram)["code"], "healthy")

    def test_queue_wait(self):
        # Single-slot generating with 1 queued
        d1 = diagnose_bottleneck({"state": "generating", "queued": 1, "tok_s": 20.0}, {})
        self.assertEqual((d1["code"], d1["severity"]), ("queue_wait", "warn"))
        self.assertIn("1", d1["summary"])

        # Idle with queued > 0
        d2 = diagnose_bottleneck({"state": "idle", "queued": 2}, {})
        self.assertEqual((d2["code"], d2["severity"]), ("queue_wait", "warn"))
        self.assertIn("2", d2["summary"])

        # Parallel batch=4 with queued=1, waiting=0 does NOT report queue_wait
        d3 = diagnose_bottleneck({"state": "generating", "queued": 1, "waiting": 0, "parallel": 4, "tok_s": 30.0}, {})
        self.assertEqual(d3["code"], "healthy")

        # Parallel batch=4 with waiting=2 DOES report queue_wait
        d4 = diagnose_bottleneck({"state": "generating", "queued": 0, "waiting": 2, "parallel": 4, "tok_s": 30.0}, {})
        self.assertEqual((d4["code"], d4["severity"]), ("queue_wait", "warn"))
        self.assertIn("2", d4["summary"])

    def test_idle(self):
        d = diagnose_bottleneck({"state": "idle", "queued": 0}, {"ram_used": 10 * GIB, "ram_total": 32 * GIB})
        self.assertEqual(d["code"], "idle")
        self.assertEqual(d["severity"], "ok")
        self.assertEqual(d["summary"], "Engine idle and ready.")

    def test_disk_read_pressure(self):
        # Generating slow with high SSD read and low GPU util
        d_gen = diagnose_bottleneck({"state": "generating", "tok_s": 5.5},
                                    {"disk_read_mb": 220.0, "gpu_util": 40})
        self.assertEqual((d_gen["code"], d_gen["severity"]), ("ssd_cold_experts", "warn"))
        self.assertIn("220", d_gen["summary"])
        self.assertIn("40%", d_gen["summary"])

        # Reading slow with high SSD read and GPU util None
        d_read = diagnose_bottleneck({"state": "reading", "prefill_tok_s_mean": 25.0, "prompt_total": 8192, "reused": 0},
                                     {"disk_read_mb": 300.0, "gpu_util": None})
        self.assertEqual((d_read["code"], d_read["severity"]), ("ssd_cold_experts", "warn"))

        # High GPU util (>= 65) means not SSD-starved
        d_fast_gpu = diagnose_bottleneck({"state": "generating", "tok_s": 5.5},
                                         {"disk_read_mb": 220.0, "gpu_util": 80})
        self.assertEqual(d_fast_gpu["code"], "healthy")

        # Good decode speed (>= 10 tok/s) means not bottlenecked
        d_fast_tok = diagnose_bottleneck({"state": "generating", "tok_s": 12.0},
                                         {"disk_read_mb": 220.0, "gpu_util": 40})
        self.assertEqual(d_fast_tok["code"], "healthy")

    def test_cold_prefill(self):
        d = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 2048, "prompt_total": 8192, "reused": 0, "prefill_tok_s_mean": 120.0},
            {"gpu_util": 85},
        )
        self.assertEqual((d["code"], d["severity"]), ("cold_prefill", "warn"))
        self.assertIn("2,048 / 8,192", d["summary"])
        self.assertIn("0%", d["summary"])

        # Falls back to prompt_tokens when prompt_total is missing
        d_fb = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 1000, "prompt_tokens": 6000, "reused": 1000},
            {},
        )
        self.assertEqual(d_fb["code"], "cold_prefill")
        self.assertIn("17%", d_fb["summary"])

        # 50% or more cached -> NOT cold_prefill
        d_warm = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 5000, "prompt_total": 10000, "reused": 5000, "prefill_tok_s_mean": 200.0},
            {"gpu_util": 90},
        )
        self.assertEqual(d_warm["code"], "healthy")

        # Short prompt (< 4096) -> NOT cold_prefill
        d_short = diagnose_bottleneck(
            {"state": "reading", "prompt_read": 512, "prompt_total": 2048, "reused": 0, "prefill_tok_s_mean": 200.0},
            {},
        )
        self.assertEqual(d_short["code"], "healthy")

    def test_healthy_and_edge_cases(self):
        d_gen = diagnose_bottleneck({"state": "generating", "tok_s": 42.3}, {"gpu_util": 94})
        self.assertEqual((d_gen["code"], d_gen["severity"]), ("healthy", "ok"))
        self.assertIn("42.3 tok/s", d_gen["summary"])
        self.assertIn("GPU 94%", d_gen["summary"])

        d_read = diagnose_bottleneck({"state": "reading", "prefill_tok_s_mean": 450.0, "prompt_total": 512}, {})
        self.assertEqual((d_read["code"], d_read["severity"]), ("healthy", "ok"))
        self.assertIn("450 tok/s", d_read["summary"])

        # Hostile/empty/weird inputs never raise
        d_weird = diagnose_bottleneck(
            {"state": "generating", "tok_s": float("nan"), "queued": -5, "prompt_total": True},
            {"ram_used": 100, "ram_total": 0, "swap_used": -10, "disk_read_mb": float("inf"),
             "gpu_util": -1, "memory_pressure": "bogus"},
        )
        self.assertEqual((d_weird["code"], d_weird["severity"]), ("healthy", "ok"))
        self.assertIsNone(d_weird["details"]["ram_pct"])
        self.assertIsNone(d_weird["details"]["swap_gib"])
        self.assertIsNone(d_weird["details"]["disk_read_mb"])
        self.assertIsNone(d_weird["details"]["memory_pressure"])
        self.assertEqual(d_weird["details"]["queued"], 0)
        self.assertEqual(diagnose_bottleneck(None, None)["code"], "idle")

        # Precedence: swap_pressure beats queue_wait
        d_prec = diagnose_bottleneck(
            {"state": "generating", "queued": 2, "tok_s": 5.0},
            {"swap_used": 6 * GIB, "ram_used": 30 * GIB, "ram_total": 32 * GIB, "memory_pressure": "critical"},
        )
        self.assertEqual(d_prec["code"], "swap_pressure")


class LiveEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.hw_now = {
            "ram_used": 12 * GIB,
            "ram_total": 32 * GIB,
            "swap_used": 1 * GIB,
            "swap_total": 4 * GIB,
            "memory_pressure": "normal",
            "gpu_util": 10,
            "disk_read_mb": 0.0,
        }
        cls.svc.telemetry = SimpleNamespace(
            snapshot=lambda: {"now": dict(cls.hw_now), "history": {}, "static": {"psutil": True}}
        )
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get_json(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def test_metrics_and_status_expose_bottleneck_and_swap(self):
        code_m, metrics = self.get_json("/metrics")
        code_s, status = self.get_json("/status")
        self.assertEqual(code_m, 200)
        self.assertEqual(code_s, 200)
        self.assertEqual(metrics["bottleneck"]["code"], "idle")
        self.assertEqual(status["bottleneck"], metrics["bottleneck"])
        self.assertEqual(metrics["hardware"]["swap_used"], 1 * GIB)
        self.assertEqual(metrics["hardware"]["swap_total"], 4 * GIB)
        self.assertEqual(metrics["hardware"]["memory_pressure"], "normal")

        # Severe memory pressure surfaces on both /metrics and /status even while idle
        prev = dict(self.hw_now)
        try:
            self.hw_now.update(ram_used=30 * GIB, swap_used=5 * GIB, memory_pressure="critical")
            _, metrics2 = self.get_json("/metrics")
            _, status2 = self.get_json("/status")
            self.assertEqual(metrics2["bottleneck"]["code"], "swap_pressure")
            self.assertEqual(metrics2["bottleneck"]["severity"], "warn")
            self.assertEqual(status2["bottleneck"], metrics2["bottleneck"])
        finally:
            self.hw_now.clear()
            self.hw_now.update(prev)


class MonitorWarning(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is needed to run the Monitor renderer")
    def test_banner_shows_warnings_and_clears_on_recovery(self):
        js = (ROOT / "serve/web/app.js").read_text(encoding="utf-8")
        start = js.index("function renderBottleneck(")
        end = js.index("function renderSwap(", start)
        scenario = """
const banner = {dataset: {}}, text = {};
const $ = id => id === "bottleneck-banner" ? banner : text;
const out = [];
for (const reading of [null, {severity: 'warn', summary: 'Memory pressure'},
                       {severity: 'critical', summary: '<critical>'},
                       {code: 'healthy', severity: 'ok', summary: 'Generating'},
                       {code: 'idle', severity: 'ok', summary: 'Ready'}]) {
  renderBottleneck(reading);
  out.push([banner.hidden, banner.dataset.severity, text.textContent]);
}
console.log(JSON.stringify(out));
"""
        output = subprocess.check_output(["node", "-e", js[start:end] + scenario], timeout=10)
        self.assertEqual(json.loads(output), [[True, "ok", ""], [False, "warn", "Memory pressure"],
                                             [False, "critical", "<critical>"], [False, "ok", "Generating"],
                                             [True, "ok", ""]])
