"""Focused tests for swap and memory pressure in hardware telemetry and Monitor."""
from __future__ import annotations

import ctypes
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import prometheus, telemetry
from serve.test_prometheus import parse as parse_prometheus

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")
GIB = 1024 ** 3


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


class SwapAndPressureTelemetry(unittest.TestCase):
    def test_read_swap_with_psutil(self):
        ps = SimpleNamespace(swap_memory=lambda: SimpleNamespace(used=2 * GIB, total=8 * GIB))
        self.assertEqual(telemetry.read_swap(ps), (2 * GIB, 8 * GIB))

    def test_read_swap_psutil_errors_and_missing_attr(self):
        for exc in (OSError("no proc"), RuntimeError("bad state")):
            ps = SimpleNamespace(swap_memory=lambda e=exc: (_ for _ in ()).throw(e))
            self.assertEqual(telemetry.read_swap(ps), (None, None))
        # Minimal fake psutil without swap_memory (like TelemetryNoDisks)
        self.assertEqual(telemetry.read_swap(SimpleNamespace()), (None, None))
        # Negative values rejected
        bad = SimpleNamespace(swap_memory=lambda: SimpleNamespace(used=-1, total=4 * GIB))
        self.assertEqual(telemetry.read_swap(bad), (None, None))

    def test_read_swap_darwin_sysctl_fallback(self):
        packed = struct.pack("<QQQII", 6 * GIB, 2 * GIB, 4 * GIB, 16384, 1)

        class FakeLib:
            def sysctlbyname(self, name, buf, size_ptr, newp, newlen):
                if name != b"vm.swapusage":
                    return -1
                ctypes.memmove(buf, packed, len(packed))
                size_ptr._obj.value = len(packed)
                return 0

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=FakeLib()), (4 * GIB, 6 * GIB))

        class FailingLib:
            def sysctlbyname(self, *args):
                return -1

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=FailingLib()), (None, None))

        class TruncatedLib:
            def sysctlbyname(self, name, buf, size_ptr, newp, newlen):
                size_ptr._obj.value = 8
                return 0

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=TruncatedLib()), (None, None))

        class RaisingLib:
            def sysctlbyname(self, *args):
                raise OSError("sysctl denied")

        self.assertEqual(telemetry.read_swap(None, platform="darwin", lib=RaisingLib()), (None, None))

    def test_read_swap_linux_proc_meminfo_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "meminfo"
            p.write_text("MemTotal:       65536000 kB\nSwapTotal:       8388608 kB\nSwapFree:        6291456 kB\n",
                         encoding="ascii")
            self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo=str(p)), (2 * GIB, 8 * GIB))

            # SwapFree > SwapTotal clamps used to 0
            p.write_text("SwapTotal:       1024 kB\nSwapFree:        2048 kB\n", encoding="ascii")
            self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo=str(p)), (0, 1024 * 1024))

            # Malformed or missing SwapFree
            p.write_text("SwapTotal:       notanumber kB\n", encoding="ascii")
            self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo=str(p)), (None, None))

        self.assertEqual(telemetry.read_swap(None, platform="linux", meminfo="/nonexistent/meminfo"), (None, None))
        self.assertEqual(telemetry.read_swap(None, platform="win32"), (None, None))

    def test_read_memory_pressure_darwin(self):
        def make_lib(level, rc=0, size=4):
            class FakeLib:
                def sysctlbyname(self, name, out_ptr, size_ptr, newp, newlen):
                    if name != b"kern.memorystatus_vm_pressure_level" or rc != 0:
                        return -1
                    out_ptr._obj.value = level
                    size_ptr._obj.value = size
                    return 0
            return FakeLib()

        self.assertEqual(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(1)), "normal")
        self.assertEqual(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(2)), "warn")
        self.assertEqual(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(4)), "critical")
        self.assertIsNone(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(99)))
        self.assertIsNone(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(1, rc=-1)))
        self.assertIsNone(telemetry.read_memory_pressure(platform="darwin", lib=make_lib(1, size=2)))

    def test_read_memory_pressure_linux_psi(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "memory"
            p.write_text("some avg10=1.25 avg60=0.50 avg300=0.10 total=100\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
                         encoding="ascii")
            self.assertEqual(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)), "normal")

            p.write_text("some avg10=5.00 avg60=2.00 avg300=1.00 total=200\n", encoding="ascii")
            self.assertEqual(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)), "warn")

            p.write_text("some avg10=25.00 avg60=12.00 avg300=4.00 total=900\n", encoding="ascii")
            self.assertEqual(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)), "critical")

            p.write_text("full avg10=50.00 avg60=12.00 avg300=4.00 total=900\n", encoding="ascii")
            self.assertIsNone(telemetry.read_memory_pressure(platform="linux", psi_path=str(p)))

        self.assertIsNone(telemetry.read_memory_pressure(platform="linux", psi_path="/nonexistent/pressure"))
        self.assertIsNone(telemetry.read_memory_pressure(platform="win32"))

    def test_telemetry_sample_populates_swap_and_pressure_safely(self):
        t = telemetry.Telemetry.__new__(telemetry.Telemetry)
        t.gpu = SimpleNamespace(ok=lambda: False)
        t.gpus = [(0, t.gpu)]
        t.ps = SimpleNamespace(
            cpu_percent=lambda interval=None: 15.0,
            virtual_memory=lambda: SimpleNamespace(total=32 * GIB, available=16 * GIB),
            swap_memory=lambda: SimpleNamespace(used=3 * GIB, total=8 * GIB),
            disk_io_counters=lambda: None,
        )
        t.fallback = None
        t.cgroup = None
        t.quota = False
        t.extra = None
        t._disk_prev = None
        with mock.patch.object(telemetry, "read_memory_pressure", return_value="warn"):
            s = t.sample()
        self.assertEqual(s["swap_used"], 3 * GIB)
        self.assertEqual(s["swap_total"], 8 * GIB)
        self.assertEqual(s["memory_pressure"], "warn")

        # Even if helpers raise unexpectedly, sample() never crashes
        with mock.patch.object(telemetry, "read_swap", side_effect=ZeroDivisionError("boom")), \
                mock.patch.object(telemetry, "read_memory_pressure", side_effect=RuntimeError("boom")):
            s2 = t.sample()
        self.assertIsNone(s2["swap_used"])
        self.assertIsNone(s2["swap_total"])
        self.assertIsNone(s2["memory_pressure"])
        self.assertEqual(s2["cpu"], 15.0)

    def test_prometheus_exports_swap_bytes_when_present(self):
        m = {"engine": {"model": "m", "max_context": 1000},
             "live": {"state": "idle", "queued": 0},
             "totals": {"requests": 0},
             "hardware": {"ram_used": 8 * GIB, "ram_total": 32 * GIB,
                          "swap_used": 2 * GIB, "swap_total": 6 * GIB}}
        got = parse_prometheus(prometheus.render(m, prometheus.Latencies().snapshot()))
        lab = 'model_name="m"'
        self.assertEqual(got[("strata:swap_used_bytes", lab)], 2 * GIB)
        self.assertEqual(got[("strata:swap_total_bytes", lab)], 6 * GIB)

        # Absent / None: omitted cleanly
        m["hardware"]["swap_used"] = None
        m["hardware"]["swap_total"] = None
        got2 = parse_prometheus(prometheus.render(m, prometheus.Latencies().snapshot()))
        self.assertNotIn(("strata:swap_used_bytes", lab), got2)
        self.assertNotIn(("strata:swap_total_bytes", lab), got2)


@unittest.skipUnless(NODE, "Node.js is needed for the Monitor renderer")
class MonitorWebUi(unittest.TestCase):
    def run_dom(self, body: str):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = (
            "const els = {};\n"
            "const $ = (id) => (els[id] ||= {id, hidden: false, textContent: '', dataset: {}, style: {}});\n"
            "const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? '–' : Number(n).toFixed(d));\n"
            "const gb = (b, d = 1) => (b == null ? '–' : fmt(b / 1073741824, d));\n"
            + function_source(app, "renderSwap")
            + body
        )
        done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
        return json.loads(done.stdout)

    def test_render_swap_states(self):
        got = self.run_dom(f"""
const GIB = {GIB};
const out = {{}};
const snap = () => ({{
  rowHidden: $('swap-row').hidden,
  progHidden: $('swap-progress').hidden,
  text: $('swap-text').textContent,
  width: $('swap-bar').style.width,
  tone: $('swap-progress').dataset.tone,
}});
renderSwap({{swap_used: null, swap_total: null}});
out.missing = snap();
renderSwap({{swap_used: 0, swap_total: 0}});
out.zero = snap();
renderSwap({{swap_used: 1 * GIB, swap_total: 8 * GIB, memory_pressure: 'normal'}});
out.normal = snap();
renderSwap({{swap_used: 2.5 * GIB, swap_total: 8 * GIB, memory_pressure: 'normal'}});
out.warnSwap = snap();
renderSwap({{swap_used: 1 * GIB, swap_total: 8 * GIB, memory_pressure: 'warn'}});
out.warnPressure = snap();
renderSwap({{swap_used: 4.5 * GIB, swap_total: 8 * GIB, memory_pressure: 'normal'}});
out.dangerSwap = snap();
renderSwap({{swap_used: 1 * GIB, swap_total: 8 * GIB, memory_pressure: 'critical'}});
out.dangerPressure = snap();
console.log(JSON.stringify(out));
""")
        self.assertTrue(got["missing"]["rowHidden"])
        self.assertTrue(got["missing"]["progHidden"])
        self.assertTrue(got["zero"]["rowHidden"])
        self.assertTrue(got["zero"]["progHidden"])
        self.assertEqual(got["normal"], {"rowHidden": False, "progHidden": False, "text": "1.0 / 8.0 GB", "width": "12.5%", "tone": ""})
        self.assertEqual(got["warnSwap"]["tone"], "warn")
        self.assertEqual(got["warnSwap"]["text"], "2.5 / 8.0 GB")
        self.assertEqual(got["warnPressure"]["tone"], "warn")
        self.assertEqual(got["warnPressure"]["text"], "1.0 / 8.0 GB · elevated pressure")
        self.assertEqual(got["dangerSwap"]["tone"], "danger")
        self.assertEqual(got["dangerPressure"]["tone"], "danger")
        self.assertEqual(got["dangerPressure"]["text"], "1.0 / 8.0 GB · critical pressure")
