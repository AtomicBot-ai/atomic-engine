"""NVML monitor fields added in PolyStrata #562."""
import unittest
from unittest.mock import Mock, patch

from serve import telemetry


class NvmlReadings(unittest.TestCase):
    def reader(self, lib):
        nvml = object.__new__(telemetry._Nvml)
        nvml.dev, nvml.lib = 1, lib
        return nvml

    def test_activity_is_distinct_from_allocated_bytes(self):
        class Driver:
            def nvmlDeviceGetUtilizationRates(self, dev, ptr):
                ptr._obj.gpu, ptr._obj.memory = 64, 41
                return 0

            def nvmlDeviceGetMemoryInfo(self, dev, ptr):
                ptr._obj.used, ptr._obj.total = 6000 << 20, 8192 << 20
                return 0

            def nvmlDeviceGetClockInfo(self, dev, kind, ptr):
                ptr._obj.value = {1: 2400, 2: 12000}[kind.value]
                return 0

            def nvmlDeviceGetCurrentClocksThrottleReasons(self, dev, ptr):
                ptr._obj.value = (1 << 35) | 4
                return 0

        sample = self.reader(Driver()).read()
        self.assertEqual((sample["util"], sample["mem_util"], sample["mem_used"]), (64, 41, 6000 << 20))
        self.assertEqual((sample["sm_clock_mhz"], sample["mem_clock_mhz"]), (2400, 12000))
        self.assertEqual(sample["throttle_reasons"], (1 << 35) | 4)

    def test_missing_functions_do_not_report_false_zeros(self):
        sample = self.reader(object()).read()
        for key in ("mem_util", "sm_clock_mhz", "mem_clock_mhz", "throttle_reasons"):
            self.assertIsNone(sample.get(key))

    def test_individual_clocks_and_mean_memory_activity(self):
        sampler = object.__new__(telemetry.Telemetry)
        a, b = Mock(), Mock()
        a.read.return_value = dict(mem_util=0, sm_clock_mhz=700, throttle_reasons=1)
        b.read.return_value = dict(mem_util=40, sm_clock_mhz=1800, throttle_reasons=0)
        sampler.gpu, sampler.gpus = a, [(0, a), (1, b)]
        sampler.ps, sampler.fallback, sampler.extra = None, Mock(), None
        sampler.fallback.ram.return_value = (1, 2)
        with patch.object(sampler, "_disk", return_value=(None, None)):
            sample = sampler.sample()
        self.assertEqual(sample["gpu_mem_util"], 20)
        self.assertEqual(sample["gpu_sm_clock_mhz"], 700)
        self.assertEqual(sample["gpus"][1]["sm_clock_mhz"], 1800)
        self.assertEqual(sample["gpus"][1]["throttle_reasons"], 0)
