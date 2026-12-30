"""One warm-up and three measured 256 -> 24 requests in each fresh process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

out = Path("results")
out.mkdir(exist_ok=True)
for name in sys.argv[2:]:
    env = {k:v for k,v in os.environ.items() if not k.startswith(("STRATA_", "POLY_NANO_"))}
    if name.startswith("off"):
        env["STRATA_POLY_MEMORY"] = "off"
    binary = "base" if name.startswith("base") else "candidate"
    exe = Path("build") / (binary + (".exe" if os.name == "nt" else ""))
    cmd = [str(exe), "--serve", "--model", sys.argv[1], "--auto",
           "--max-context", "4096", "--no-echo-guard"]
    with (out/(name+".stderr")).open("w") as err, (out/(name+".jsonl")).open("w") as stats:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True, env=env)
        try:
            for line in p.stdout:
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError("startup failed, see "+name+".stderr")
            for seed in range(4):
                ids = [1000 + ((i*7919 + seed*139) % 19000) for i in range(256)]
                start = time.perf_counter()
                print("GEN 24 temperature=0 "+",".join(map(str,ids)), file=p.stdin, flush=True)
                tokens, times = [], []
                for line in p.stdout:
                    if line.startswith("T "):
                        times.append(time.perf_counter())
                        tokens.append(int(line.split()[1]))
                    if line.startswith("DONE "):
                        d = line.split()
                        assert int(d[1]) == len(tokens) == 24 and d[5] == "length", line
                        assert int(d[2]) == int(d[14]) == len(ids) and not int(d[8]), line
                        row = dict(run=name, seed=seed, n=len(ids), ids=tokens, pp_ms=float(d[3]),
                                   ttft_ms=round(1000*(times[0]-start),2),
                                   tg_ms=round(1000*(times[-1]-times[0]),2),
                                   wall_ms=round(1000*(time.perf_counter()-start),2),
                                   proposed=int(d[7]), read=int(d[14]), reused=int(d[8]))
                        print(json.dumps(row), file=stats, flush=True)
                        print(name,seed,row["ttft_ms"],row["tg_ms"],flush=True)
                        break
                    if line.startswith(("BAD","ERR")):
                        raise RuntimeError(line)
                else:
                    raise RuntimeError("worker exited")
            print("QUIT",file=p.stdin,flush=True)
            assert p.wait(timeout=45) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
