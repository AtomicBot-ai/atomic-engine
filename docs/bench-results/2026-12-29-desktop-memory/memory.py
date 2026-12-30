"""Single Windows x64 GPU. Run one case in a fresh process. Model paths come from the environment."""

import csv
import ctypes as c
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

MiB = 1 << 20
k = c.WinDLL("kernel32", use_last_error=True)
ps = c.WinDLL("psapi", use_last_error=True)
nv = c.CDLL("nvml.dll")
gpu = c.c_void_p()


def ok(rc):
    if rc:
        raise RuntimeError(f"NVML {rc}")


ok(nv.nvmlInit_v2())
ok(nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(gpu)))


class Counters(c.Structure):
    _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32)] + [
        (key, c.c_size_t)
        for key in "peak_ws ws pp pkpp np pknp pf pkpf private".split()
    ]


class Region(c.Structure):
    _fields_ = [
        ("base", c.c_uint64),
        ("alloc", c.c_uint64),
        ("protect", c.c_uint32),
        ("partition", c.c_uint16),
        ("size", c.c_uint64),
        ("state", c.c_uint32),
        ("access", c.c_uint32),
        ("kind", c.c_uint32),
    ]


assert c.sizeof(Region) == 48 and c.sizeof(Counters) == 80


def sample(handle):
    ram = (c.c_uint64 * 8)()
    ram[0] = 64
    if not k.GlobalMemoryStatusEx(c.byref(ram)):
        raise c.WinError(c.get_last_error())
    video = (c.c_uint64 * 3)()
    ok(nv.nvmlDeviceGetMemoryInfo(gpu, c.byref(video)))
    out = dict(available=ram[2], gpu_used=video[2], gpu_free=video[1])
    if handle:
        pm = Counters(c.sizeof(Counters))
        if not ps.GetProcessMemoryInfo(handle, c.byref(pm), pm.cb):
            raise c.WinError(c.get_last_error())
        out.update(ws=pm.ws, private=pm.private, peak_ws=pm.peak_ws)
    return {key: round(value / MiB, 1) for key, value in out.items()}


# Query residency without reading mapped bytes. Sample 1 page per 64 KiB.
def mapped(handle, model, classify=False):
    counts = dict(ple=0, experts=0, ffn=0, other=0)
    pos = 0
    region = Region()
    name = c.create_unicode_buffer(2048)
    total = valid = 0
    stride = 65536
    while k.VirtualQueryEx(handle, c.c_void_p(pos), c.byref(region), 48):
        pos = region.base + region.size
        if region.state != 0x1000 or region.kind != 0x40000:
            continue
        if not ps.GetMappedFileNameW(handle, c.c_void_p(region.base), name, len(name)):
            continue
        if Path(name.value).name.lower() != model.name.lower():
            continue
        total += region.size
        for start in range(region.base, pos, stride * 8192):
            addresses = range(start, min(start + stride * 8192, pos), stride)
            data = (c.c_uint64 * (2 * len(addresses)))()
            data[::2] = addresses
            if not ps.QueryWorkingSetEx(handle, data, c.sizeof(data)):
                raise c.WinError(c.get_last_error())
            valid += sum(x & 1 for x in data[1::2]) * stride
            if classify:
                from parts import count_pages

                count_pages(
                    counts, model, (x - region.alloc for x in addresses), data[1::2]
                )
    extra = {}
    if classify and abs(total - model.stat().st_size) < 65536:
        extra = {"valid_" + k: round(v * stride / MiB, 1) for k, v in counts.items()}
    return dict(
        mapped=round(total / MiB, 1), mapped_valid_est=round(valid / MiB, 1), **extra
    )


def series(start, n):
    return [start + (i * 317) % 12000 for i in range(n)]


def run(tag, family, ctx, variant):
    model = Path(os.environ[family.upper() + "_GGUF"])
    cmd = [
        "build/strata-poly.exe",
        "--serve",
        "--model",
        str(model),
        "--max-context",
        str(ctx),
    ]
    cmd += ["--auto"] if family == "muse" else ["--ple-io", "mmap"]
    env = os.environ.copy()
    for key in ("STRATA_GPU_EXPERTS", "STRATA_POLY_MIRROR", "STRATA_POLY_MIRROR_LENT"):
        env.pop(key, None)
    if variant == "nolent":
        env["STRATA_POLY_MIRROR_LENT"] = "0"
    elif variant == "notile":
        env["STRATA_MUSE_IQ_TILE"] = "0"
        env["STRATA_MUSE_IQ3S_TILE"] = "0"
    elif variant != "base":
        raise ValueError(variant)
    rows = []

    def record(label, **extra):
        row = dict(
            tag=tag, stage=label, secs=round(time.perf_counter() - start, 3), **extra
        )
        rows.append(row)
        print(row, flush=True)
        with open(tag + ".csv", "w", newline="") as f:
            w = csv.DictWriter(
                f, dict.fromkeys(k for r in rows for k in r), lineterminator="\n"
            )
            w.writeheader()
            w.writerows(rows)

    start = time.perf_counter()
    record("before", **sample(None))
    with (
        open(tag + ".log", "xb") as err,
        open(tag + ".out", "x") as out,
        subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            env=env,
        ) as p,
    ):
        handle = c.c_void_p(int(p._handle))
        stop = threading.Event()
        history = []
        errors = []

        def monitor():
            try:
                while not stop.is_set():
                    history.append(sample(handle))
                    stop.wait(0.10)
            except Exception as e:
                errors.append(e)

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()

        def snapshot(label, delay=0.65, **extra):
            time.sleep(delay)
            if errors:
                raise errors[0]
            stats = sample(handle)
            window = history[:] + [stats]
            history.clear()
            record(
                label,
                **stats,
                **mapped(handle, model, variant != "base"),
                **extra,
                min_avail=min(s["available"] for s in window),
                max_gpu=max(s["gpu_used"] for s in window),
                max_private=max(s["private"] for s in window),
            )

        def read(prefix):
            ids = []
            for line in p.stdout:
                if line.startswith("T "):
                    ids.append(int(line.split()[1]))
                else:
                    print(line.rstrip(), file=out, flush=True)
                if line.startswith(("ERR", "BAD")):
                    raise RuntimeError(line)
                if line.startswith(prefix):
                    return line.split(), ids
            raise RuntimeError("engine exited, see " + tag + ".log")

        def req(label, tokens):
            print(
                "GEN 16 temperature=0 " + ",".join(map(str, tokens)),
                file=p.stdin,
                flush=True,
            )
            done, ids = read("DONE ")
            if not ids or int(done[2]) != len(tokens):
                raise RuntimeError(done)
            snapshot(
                label,
                n=len(tokens),
                reused=int(done[8]),
                pp_ms=float(done[3]),
                generated=len(ids),
                decode_ms=float(done[4]),
            )
            return tokens + ids

        try:
            read("READY ")
            snapshot("ready")
            a = req("first", series(1000, 3072))
            a = req("follow", a + series(20000, 128))
            req("switch", series(40000, 1536))
            last = req("resume", a + series(22000, 64))
            if ctx == 32768 and family == "qwen":
                req("long", series(60000, 31744))
                snapshot("long_idle", 5)
                req("short1", series(15000, 256))
                last = req("short2", series(35000, 256))
            snapshot("idle", 5)
            print("VRAM 2048", file=p.stdin, flush=True)
            read("VRAM ")
            snapshot("reserve2g")
            req("continue", last + series(27000, 64))
        finally:
            stop.set()
            thread.join()
            if p.poll() is None:
                print("QUIT", file=p.stdin, flush=True)
    if p.returncode:
        raise RuntimeError(p.returncode)
    time.sleep(2)
    record("exit", **sample(None))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
