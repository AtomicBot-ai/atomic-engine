"""Atomic adaptation of the #8413 Qwen4 memory margins in PolyStrata 30a998176313."""
import os
import unittest
from unittest import mock

from serve import server
from serve import telemetry
from serve.server_parts import engines
from strata_control import user_args

VRAM = "--vram-reserve-mib"
RAM = "--conversation-cache-min-free-mib"


class MemoryGuard(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for key in ("STRATA_RAM_KEEP_GIB", "STRATA_QWEN4_MEMORY_GUARD", "STRATA_NO_QWEN4_MEMORY_GUARD"):
            os.environ.pop(key, None)
        self.cfg = dict(exe="strata-poly.exe", model_name="qwen4-35b-a3b-poly", backend="cuda",
                        memory_guard=True, args=["--model", "file.gguf"])
        for patch in (mock.patch.object(engines, "sys", platform="win32"),
                      mock.patch.object(engines, "engine_has_text", return_value=True),
                      mock.patch.object(telemetry._CpuRamFallback, "ram", return_value=(0, 31 << 30))):
            patch.start()
            self.addCleanup(patch.stop)

    def start(self, mib=8188, archs=("sm_89",), **kwargs):
        cfg = {**self.cfg, **kwargs}
        return engines.qwen4_memory_guard_args(cfg, cfg["args"], user_args.capture(cfg), backend=cfg["backend"],
                                               archs=archs, vram_mib=mib, exe=cfg["exe"], announce=False)

    def test_ram_rounding_and_unknown_capacity(self):
        for size, want in ((31.1, 7), (32, 7), (16, 5), (25, 5), (26, 6), (64, 8),
                           (0, 0), (None, 0), ("bad", 0), (float("inf"), 0)):
            self.assertEqual(engines.qwen4_ram_keep_gib(size), want)

    def test_lower_upstream_floors_never_replace_atomic_default(self):
        args = self.cfg["args"]
        for mib in (8188, 12288):
            self.assertEqual(self.start(mib), args + [RAM, "7168"])
        self.assertEqual(self.start(16380), args + [VRAM, "1280", RAM, "7168"])
        self.assertEqual(args, ["--model", "file.gguf"])

    def test_preserve_manual_choices_and_unstamped_legacy_flags(self):
        saved = self.cfg["args"] + [VRAM, "512"]
        self.assertEqual(self.start(args=saved, args_written=saved)[3], "1024")
        self.assertEqual(self.start(args=saved, args_written=saved, user_args=[VRAM, "512"])[3], "512")
        self.assertEqual(self.start(args=saved, args_written=saved[:-1] + ["2048"])[3], "512")
        self.assertEqual(self.start(args=saved)[3], "512")
        for flag in (RAM, "--host-budget-mib", "--ram-experts-mib"):
            own = saved + [flag, "4096"]
            self.assertEqual(self.start(args=own), own)
        self.assertEqual(self.start(env={"STRATA_RAM_KEEP_GIB": "9"})[-1], "9216")
        self.assertEqual(self.start(env={"STRATA_RAM_KEEP_GIB": "0"}), self.cfg["args"])

    def test_bogus_explicit_ram_does_not_create_invalid_launch_flags(self):
        for value in ("nan", "inf", "unknown", "16385"):
            self.assertEqual(self.start(env={"STRATA_RAM_KEEP_GIB": value}), self.cfg["args"])

    def test_unsupported_or_disabled_leaves_args_alone(self):
        for kwargs in (dict(arch="qwen35moe"), dict(memory_guard=False), dict(backend="metal"),
                       dict(backend="hip", archs=["gfx1151"]), dict(archs=["sm_121"]), dict(mib=None),
                       dict(gpu=[0, 1]), dict(env={"STRATA_NO_QWEN4_MEMORY_GUARD": "1"})):
            self.assertEqual(self.start(**kwargs), self.cfg["args"], kwargs)
        engines.engine_has_text.return_value = None
        self.assertEqual(self.start(16380), self.cfg["args"])

    def test_server_windows_default_and_linux_opt_in(self):
        cfg = dict(self.cfg)
        del cfg["memory_guard"]
        with mock.patch.object(server, "qwen4_windows_discrete_card", return_value=True), \
                mock.patch.object(server, "qwen4_windows_card_gib", return_value=16), \
                mock.patch.object(server, "_qwen4_host_ram_gib", return_value=31), \
                mock.patch.object(server, "engine_has_text", side_effect=lambda exe, flag: flag == RAM.encode()), \
                mock.patch.object(server, "_qwen4_is_windows", return_value=True) as windows:
            before = server.engine_args({**cfg, "memory_guard": False}, announce=False)
            self.assertNotIn(RAM, before)
            self.assertNotIn(VRAM, before)
            self.assertEqual(server.engine_args(cfg, announce=False), before + [VRAM, "1280", RAM, "7168"])
            windows.return_value = False
            self.assertEqual(server.engine_args(cfg, announce=False), before)
            os.environ["STRATA_QWEN4_MEMORY_GUARD"] = "1"
            self.assertEqual(server.engine_args(cfg, announce=False), before + [RAM, "7168"])
