"""Run in a disposable copy of the CUDA sources after saving the unmodified executable."""
from pathlib import Path
src = Path("engine/src/poly/memory_report.hpp")
old = src.read_text()
needle = "        sample(before);"
assert old.count(needle) == 1
src.write_text(old.replace(needle, needle + """
        // Test-only one-shot pressure. No additional application allocations.
        if (before.ram_available && std::remove("ram.pressure") == 0)
            before.ram_reserve = *before.ram_available + (uint64_t(8) << 30);
        if (before.gpu_free && std::remove("gpu.pressure") == 0)
            before.gpu_reserve = *before.gpu_free + (uint64_t(256) << 20);
"""))
