#!/usr/bin/env python3
"""Install, copy one GGUF, or measure one profile on an explicitly selected phone."""
import argparse
import array
import hashlib
import math
import pathlib
import shlex
import subprocess
import sys
import time

APP = "com.atomicengine.qwen4"
FILES = ["Qwen4-35B-A3B-AD-IQ2_XS.gguf", "Qwen4-35B-A3B-AD-Q4_K_M-Compact.gguf"]


def compare(cpu, vk):
    def read(path):
        values = array.array("f", path.read_bytes())
        if sys.byteorder != "little":
            values.byteswap()
        if not values or not all(map(math.isfinite, values)):
            raise ValueError("Missing or non-finite logits")
        return values
    a, b = read(cpu), read(vk)
    if len(a) != len(b):
        raise ValueError("Vocabulary size mismatch")
    norm = lambda x: math.sqrt(math.fsum(v*v for v in x))
    error = norm(x-y for x, y in zip(a, b)) / norm(a)
    cosine = math.fsum(x*y for x, y in zip(a, b)) / (norm(a)*norm(b))
    print(f"First-token logits: top IDs {a.index(max(a))}, {b.index(max(b))}, "
          f"cosine {cosine:.7f}, relative L2 {error:.7f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("serial", help="adb devices serial")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("install").add_argument("apk", type=pathlib.Path)
    commands.add_parser("copy").add_argument("model", type=pathlib.Path)
    bench = commands.add_parser("measure")
    bench.add_argument("quant", choices=["iq2", "q4"])
    bench.add_argument("backend", choices=["cpu", "vulkan", "graph", "hybrid"])
    bench.add_argument("out", type=pathlib.Path)
    bench.add_argument("--mib", type=int)
    bench.add_argument("--once", action="store_true")
    bench.add_argument("--long", action="store_true", help="Count to 100 for sustained decode")
    bench.add_argument("--tokens", type=int, default=128)
    bench.add_argument("--block-ms", type=int, default=0, help="OpenMP active wait in ms (-1 restores the runtime default)")
    bench.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    bench.add_argument("--prompt-threads", type=int, choices=range(1, 9), help="Defaults to --threads")
    args = parser.parse_args()
    if args.action == "measure" and not 1 <= args.tokens <= 256:
        parser.error("--tokens must be between 1 and 256")
    adb = ["adb", "-s", args.serial]

    def shell(command, **options):
        return subprocess.check_output(adb + ["shell", "-T", command], **options)

    def private(command, **options):
        return shell(f"run-as {APP} sh -c " + shlex.quote(command), **options)

    if args.action == "install":
        subprocess.run(adb + ["install", "-r", str(args.apk)], check=True)
        return
    shell(f"am force-stop {APP}")
    private("mkdir -p files")
    if args.action == "copy":
        name = args.model.name
        if name not in FILES:
            parser.error("Expected one of " + ", ".join(FILES))
        digest = hashlib.sha256()
        with args.model.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                digest.update(block)
        sha = digest.hexdigest()
        if private(f"cd files && if test -f {name}; then sha256sum {name}; fi").startswith(sha.encode()):
            print("Matching file already installed")
        else:
            print(f"Transferring {name} directly to app storage", flush=True)
            with args.model.open("rb") as f:
                private(f"cd files && cat > {name}.part && "
                        f'test "$(sha256sum {name}.part | cut -d" " -f1)" = {sha} && '
                        f"mv {name}.part {name}", stdin=f)
            print("Verified SHA-256", sha)
        shell(f"am start -n {APP}/.MainActivity")
        return

    q = int(args.quant == "q4")
    mode = {"cpu": 1, "vulkan": 2, "graph": 3, "hybrid": 4}[args.backend]
    mib = args.mib or [4096, 6144][q]
    dest = args.out / args.serial / f"{args.quant}-{mib}"
    if args.long:
        dest = dest / "long"
    dest.mkdir(parents=True, exist_ok=True)
    base = dest / args.backend
    # Never compare a failed run against a stale output from the same profile.
    for ext in (".logits", ".txt"):
        if base.with_suffix(ext).exists():
            parser.error("Use a fresh output directory for a repeated measurement")
    prompt = "long" if args.long else "short"
    private(f"cd files && test -s {FILES[q]} && rm -f result failure logits first && echo '{q} {mode} {mib} {int(args.once)} {args.tokens} {args.block_ms} {args.threads} {prompt} {args.prompt_threads or args.threads}' > measure")
    device = shell("getprop ro.product.model; getprop ro.build.fingerprint")
    base.with_suffix(".before").write_bytes(device + shell("dumpsys thermalservice"))
    shell(f"am start -W -n {APP}/.MainActivity")
    deadline = time.monotonic() + 1800
    next_sample = 0
    reported = False
    while time.monotonic() < deadline:
        state = private("cd files && if test -f failure; then cat failure >&2; exit 1; "
                        "elif test -f result; then cat result; fi")
        if state:
            break
        if not reported:
            first = private("cd files && if test -f first; then cat first; fi")
            if first:
                print(first.decode(), flush=True)
                reported = True
        if time.monotonic() >= next_sample:
            sample = shell(f'pid=$(pidof {APP}); date +%s; dumpsys power | grep mWakefulness=; '
                           f'if test -n "$pid"; then run-as {APP} grep -E "Cpus_allowed_list|VmRSS|VmSwap" /proc/$pid/status; '
                           f'run-as {APP} grep "^read_bytes:" /proc/$pid/io; fi; '
                           'for p in /sys/devices/system/cpu/cpufreq/policy*; do '
                           'echo "$p $(cat "$p/scaling_cur_freq") $(cat "$p/scaling_max_freq")"; done; '
                           'dumpsys thermalservice | grep "Thermal Status" || true')
            with base.with_suffix(".device").open("ab") as f:
                f.write(sample)
            next_sample = time.monotonic() + 8
        if not shell(f"pidof {APP} || true").strip():
            raise RuntimeError("App exited. Inspect adb logcat for a crash or memory pressure.")
        time.sleep(2)
    else:
        raise TimeoutError("No result within 30 minutes")
    base.with_suffix(".after").write_bytes(shell("dumpsys thermalservice"))
    base.with_suffix(".txt").write_bytes(device + state)
    base.with_suffix(".logits").write_bytes(private("cat files/logits"))
    print((device + state).decode())
    cpu, vk = dest / "cpu.logits", dest / "vulkan.logits"
    reference = vk if args.backend in ("graph", "hybrid") and vk.exists() else cpu
    if reference != base.with_suffix(".logits") and reference.exists():
        compare(reference, base.with_suffix(".logits"))
        if args.backend == "hybrid" and reference == vk:
            def field(path, label):
                return next((line[len(label):] for line in path.read_text().splitlines()
                             if line.startswith(label)), None)
            for label in ("First decode logits FNV64 ", "Answer "):
                a = field(vk.with_suffix(".txt"), label)
                b = field(base.with_suffix(".txt"), label)
                match = "unavailable" if a is None or b is None else "match" if a == b else "different"
                print(f"{label.strip()} vs Vulkan: {match}")
    elif cpu.exists() and vk.exists():
        compare(cpu, vk)


if __name__ == "__main__":
    main()
