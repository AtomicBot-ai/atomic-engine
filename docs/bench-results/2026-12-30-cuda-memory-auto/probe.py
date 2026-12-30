"""Run one CUDA worker on synthetic prompts. See README for the pressure builds."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import time

model, mode, path = sys.argv[1:4]
name = model + "-" + mode
nano = model == "nano"
staged = model == "staged"
out = Path("results")
out.mkdir(exist_ok=True)
log = out / (name + ".stderr")
env = {k:v for k,v in os.environ.items() if not k.startswith(("STRATA_", "POLY_NANO_"))}
env["STRATA_POLY_MEMORY"] = "off" if mode == "off" else "auto"
if staged:
    env.update(STRATA_MUSE_GPU_FFN_LAYERS="31", STRATA_MUSE_CPU_FFN="0")
if mode == "plain":
    del env["STRATA_POLY_MEMORY"]
exe = Path("build") / ("probe" if mode == "pressure" else "candidate")
if os.name == "nt":
    exe = exe.with_suffix(".exe")
cmd = [str(exe), "--serve", "--model", path, "--auto", "--max-context", "4096"]
if nano:
    cmd += ["--no-echo-guard"]
else:
    cmd += ["--eos-ids","2147483647","--no-grammar","--prompt-cache","0"]
cmd += sys.argv[4:]

def events():
    return [json.loads(l[12:]) for l in log.read_text(errors="replace").splitlines()
            if l.startswith("POLY_MEMORY ") and l.endswith("}")]

def wait(op):
    until = time.monotonic() + 15
    while time.monotonic() < until and p.poll() is None:
        if any(e.get("operation") == op and e["phase"] == "balance_after" for e in events()):
            print(op, flush=True)
            return
        time.sleep(.1)
    raise RuntimeError("Missing "+op)

def request(case, seed, stop=False):
    ids = [1000 + ((i*7919 + seed*139) % 19000) for i in range(256)]
    t0 = time.monotonic()
    print("GEN "+("128" if stop else "24")+" temperature=0 "+",".join(map(str,ids)), file=p.stdin, flush=True)
    tokens, times = [], []
    for line in p.stdout:
        if line.startswith("T "):
            times.append(time.monotonic())
            tokens.append(int(line.split()[1]))
            if len(tokens)==4 and stop:
                print("STOP", file=p.stdin, flush=True)
        if line.startswith("DONE "):
            d = line.split()
            row = dict(case=case, seed=seed, n=len(ids), ids=tokens, pp_ms=float(d[3]),
                       ttft_ms=round(1000*(times[0]-t0),2), tg_ms=round(1000*(times[-1]-times[0]),2),
                       wall_ms=round(1000*(time.monotonic()-t0),2), end=d[5], proposed=int(d[7]),
                       reused=int(d[8]), read=int(d[14]))
            print(json.dumps(row), file=stats, flush=True)
            print(name,case,d[5],len(tokens),d[3],row["tg_ms"],flush=True)
            assert int(d[1])==len(tokens) and int(d[2])==len(ids), line
            assert (d[5]=="cancel" if stop else d[5]=="length" and len(tokens)==24),line
            assert not int(d[8]) and int(d[14])==len(ids),line
            return tokens
        if line.startswith(("BAD","ERR")):
            raise RuntimeError(line)
    raise RuntimeError("worker died")

for f in ["ram.pressure", "gpu.pressure"]:
    Path(f).unlink(missing_ok=True)
# Only on an exclusive Linux test GPU. Keep space aside through one request
# so the next idle check can see a genuine increase in available VRAM.
if mode=="recovery":
    assert nano and sys.platform=="linux"
    cuda = ct.CDLL("libcudart.so.13")
    held = ct.c_void_p()
    assert cuda.cudaMalloc(ct.byref(held), ct.c_size_t(768 << 20)) == 0
with log.open("w") as err, (out/(name+".jsonl")).open("w") as stats:
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
    try:
        for line in p.stdout:
            if line.startswith("READY "): break
        else: raise RuntimeError(log.read_text(errors="replace")[-650:])
        request("warm",0)
        ref = request("fresh",1)
        if mode=="load":
            # Use only on an exclusive Linux test GPU.
            assert nano and sys.platform=="linux"
            cuda = ct.CDLL("libcudart.so.13")
            held = ct.c_void_p()
            free, total = ct.c_size_t(), ct.c_size_t()
            assert cuda.cudaMemGetInfo(ct.byref(free), ct.byref(total))==0
            extra = max(0, free.value - (1280 << 20))
            if extra:
                assert cuda.cudaMalloc(ct.byref(held), ct.c_size_t(extra))==0
            try:
                wait("reduce_nano_cache")
                request("trimmed",1)
                request("cancel",2,True)
            finally:
                if held.value:
                    assert cuda.cudaFree(held)==0
                assert cuda.cudaDeviceReset()==0
            wait("recover_nano_cache")
            request("recovered",1)
        elif mode=="recovery":
            wait("reduce_nano_cache")
            request("cancel",2,True)
            assert cuda.cudaFree(held)==0
            assert cuda.cudaDeviceReset()==0
            wait("recover_nano_cache")
            request("recovered",1)
        elif mode=="pressure":
            if nano or model=="qwen":
                Path("gpu.pressure").touch()
                wait("reduce_nano_cache" if nano else "reduce_gpu_cache")
            else:
                Path("ram.pressure").touch()
                wait("advise_muse_pages")
                if not staged:
                    Path("ram.pressure").touch()
                    wait("reduce_muse_tiles")
            if model=="qwen":
                # A new read can refill the arena before the idle deadline.
                wait("recover_gpu_cache")
            else:
                request("trimmed",1)
            request("cancel",2,True)
            if model!="qwen" and not staged:
                wait("recover_nano_cache" if nano else "recover_muse_tiles")
            request("after" if staged else "recovered",1)
        else:
            request("cancel",2,True)
            request("after",1)
        print("QUIT",file=p.stdin,flush=True)
        assert p.wait(timeout=45)==0
        assert bool(events()) == (mode not in ("plain","off"))
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
