"""Windows only. Check the installed launcher and native R2 options without a GGUF download."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "terminal"))
from strata_control import ds41_package, ds41_windows


def main():
    if sys.platform != "win32" or not __debug__:
        sys.exit("Run on Windows with python launch_probe.py")
    binding = ds41_package.probe_windows(root / "runtime" / "atomic-engine-r2.exe", [])
    exe = Path(binding["exe"])
    head = root / "micro1214-59d18299467d.bin"
    parent = dict(os.environ)
    parent["PATH"] = os.pathsep.join(binding["lib_dirs"] + [parent["PATH"]])
    before = parent.copy()
    prefix = "STRATA_POLY_DS41_"
    with tempfile.TemporaryDirectory() as tmp:
        # Empty local files stop the program at the GGUF reader. No HTTP listener or weights.
        model = Path(tmp) / "missing model.gguf"
        model.touch()
        base = ["--model", str(model), "--draft", str(model)]
        micro = ["--micro", str(head)]
        for options, mode, swap in [(micro, "b40", True), ([], "full", False),
                                    (micro + ["--mode", "b35"], "b35", False),
                                    (micro + ["--no-dynamic-cache"], "b40", False),
                                    (micro + ["--mode", "full"], "full", False)]:
            args, env = ds41_windows.launch(exe, base + options, parent)
            assert args.count("--serve") == 1 and parent == before
            assert (env.get(prefix + "VERIFY_SWAP") == "1") == swap
            assert (env.get(prefix + "FULL_SIX") == "1") == (mode == "full")
            if mode == "full":
                assert prefix + "MICRO_HEAD" not in env
            else:
                assert env[prefix + "MICRO_PHASE"] == "both" and env[prefix + "MICRO_CAP"] == mode[1:]
            if swap:
                assert [env[prefix + "VERIFY_SWAP_" + k] for k in ("EVERY", "MAX", "TOTAL")] == ["32", "16", "256"]
            if not options or options == micro:
                result = subprocess.run([exe, *args], env=env, cwd=exe.parent, stdin=subprocess.DEVNULL,
                                        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
                marker = f"DS41_AUTO mode={mode} verify_swap={int(swap)}"
                assert result.returncode and marker in result.stderr, result.stderr[-1000:]
                print(marker, "validated with an intentionally empty GGUF")
        for options, env in [(["--mode", "b40"], parent), (micro + micro, parent),
                             (micro, dict(parent, strata_poly_ds41_micro_phase="verify")),
                             (["--micro", str(model)], parent)]:
            try:
                ds41_windows.launch(exe, base + options, env)
            except ValueError:
                continue
            raise AssertionError("invalid launch accepted")
    print("PASS DS41_WINDOWS_LAUNCH", binding["exe_sha256"])


if __name__ == "__main__":
    main()
