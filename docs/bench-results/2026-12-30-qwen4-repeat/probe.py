"""Run the Qwen4 repeatability check on a single Windows CUDA worker."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-29-memory-speed"))
import measure

# Presets change only the named factor relative to the corresponding adaptive run.
def run(mode, trial, model, prompts):
    tag = f"{mode}-{trial}"
    output = Path(f"{tag}.json")
    if output.exists():
        raise FileExistsError(output)
    log = Path(f"{tag}.log")
    mtp = mode.startswith("mtp")
    config = mode.split("-", 1)[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["Q4_PROBE"] = "1"
    cmd = [str(measure.exe), "--serve", "--model", str(model), "--max-context", "4096",
           "--eos-ids", "2147483647", "--no-grammar", "--ple-io", "mmap"]
    if not mtp:
        cmd += ["--no-draft", "--window", "1", "--lookup", "0"]
    if config in ("quarter", "sync"):
        cmd += ["--cpu-share", "0.25"]
    if config == "sync":
        env["STRATA_POLY_ASYNC_RETURN"] = "0"
    if config == "fixed":
        env["STRATA_GPU_EXPERTS"] = "3500"
    if config not in ("base", "quarter", "sync", "fixed"):
        raise ValueError(config)
    print(tag, flush=True)
    requests = []
    with log.open("xb") as err:
        p = sp.Popen(cmd, env=env, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, text=True)
        info = {}

        def read(prefix):
            ids = []
            for line in p.stdout:
                if line.startswith("INFO "):
                    info.update(item.split("=", 1) for item in line.split() if "=" in item)
                if line.startswith("T "):
                    ids.append(int(line.split()[1]))
                if line.startswith(("BAD", "ERR")):
                    raise RuntimeError(line)
                if line.startswith(prefix):
                    return ids, line.split()
            raise RuntimeError(log.read_text(errors="replace")[-900:])

        def gen(case):
            print("GEN 64 temperature=0 " + ",".join(map(str, prompts[case])), file=p.stdin, flush=True)
            ids, d = read("DONE ")
            assert len(ids) == int(d[1]) == 64 and d[5] == "length", d
            assert int(d[14]) == int(d[2]) == 1024 and int(d[8]) == 0, d
            assert mtp or int(d[7]) == 0, d
            requests.append(dict(case=case, tokens=ids, accepted=int(d[6]), offered=int(d[7]),
                                 hits=int(d[9]), lookups=int(d[10]), pf=[], top=[], steps=[]))

        try:
            read("READY ")
            gen(0)
            measure.card()
            for i in (1, 2, 3):
                gen(i)
            with sp.Popen([sys.executable, measure.__file__, "hold"], text=True,
                          stdin=sp.PIPE, stdout=sp.PIPE) as holder:
                try:
                    if holder.stdout.readline().strip() != "HELD":
                        raise RuntimeError("Missing competing process")
                    time.sleep(2.2)
                    free, _ = measure.card()
                    for i in (4, 5, 6):
                        gen(i)
                finally:
                    holder.stdin.close()
            assert holder.returncode == 0
            print("QUIT", file=p.stdin, flush=True)
            assert p.wait(timeout=45) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    index = -1
    cache_set = None
    for line in log.read_text(errors="replace").splitlines():
        if "cache set " in line and " fnv " in line:
            cache_set = line.split()[-1]
        if not line.startswith("PROBE "):
            continue
        _, kind, *v = line.split()
        if kind == "GEN":
            assert v == ["1", "0"], v
            index += 1
        elif kind == "PF":
            requests[index]["pf"].append([*map(int, v[:5]), *v[5:]])
        elif kind == "STEP":
            requests[index]["steps"].append([int(v[0]), int(v[1]), v[2]])
        elif kind == "TOP":
            i, picked, best, x, second, y, digest = v
            r = requests[index]
            assert int(i) == len(r["top"]) and int(best) == int(picked) == r["tokens"][int(i)]
            r["top"].append([int(best), float(x), int(second), float(y), digest])
    assert index == len(requests) - 1
    for r in requests:
        assert len(r["top"]) == (1 if mtp else 64)
        assert r["pf"] and r["steps"]
    result = dict(tag=tag, slots=int(info["expert_slots"]), cache_set=cache_set,
                  free_mib=free, requests=requests)
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(tag, result["slots"], cache_set, free, [r["top"][0][4] for r in requests], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    model = Path(os.environ["QWEN_GGUF"])
    prompts = measure.prompts(model)
    for mode in sys.argv[1:]:
        for trial in (1, 2):
            run(mode, trial, model, prompts)
            time.sleep(2)
