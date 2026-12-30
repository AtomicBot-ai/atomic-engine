"""Paired Auto prefill measurements with the first-logit probe in probe.py."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time


def run(family, fixed, auto, name):
    nano = family == "nano"
    model = "nano.gguf" if nano else str(next(Path(".").glob("Muse*gguf")))
    cmd = ["build/strata-poly", "--serve", "--model", model, "--auto", "--max-context", "4096"]
    if fixed:
        cmd.append("--deterministic")
    cmd += ["--no-echo-guard"] if nano else ["--eos-ids","2147483647","--no-grammar","--prompt-cache","0"]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("STRATA_", "POLY_NANO_"))}
    if not auto:
        if nano:
            env.update(POLY_NANO_IQ_STREAM="0", POLY_NANO_IQ_PREFILL="0")
        else:
            env.update(STRATA_MUSE_FAST_PREFILL="0")
    log = Path(name+".stderr")
    buf = Path("first.f32")
    if buf.exists():
        raise FileExistsError(buf)
    print(name, flush=True)
    rows = []
    with log.open("xb") as err:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
        try:
            for line in p.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError(log.read_text()[-600:])
            # Muse evaluates the last token separately. Nano reads all rows.
            extra = int(not nano)
            cases = [(256,0),(1024,1),(1024,2),(1024,3),(2048,4)]
            if fixed:
                cases.append((1024,1))
            for n, seed in cases:
                ids = [1000 + ((i*7919 + seed*139) % 19000) for i in range(n+extra)]
                req = "GEN 16 temperature=0 " + ",".join(map(str,ids))
                tokens, times = [], []
                start = time.monotonic()
                print(req, file=p.stdin, flush=True)
                for line in p.stdout:
                    if line.startswith("T "):
                        times.append(time.monotonic())
                        tokens.append(int(line.split()[1]))
                    elif line.startswith("DONE "):
                        elapsed = time.monotonic()-start
                        d = line.split()
                        break
                    elif line.startswith(("ERR","BAD")):
                        raise RuntimeError(line)
                else:
                    raise RuntimeError(log.read_text()[-600:])
                assert int(d[1]) == len(tokens) == 16 and int(d[8]) == 0 and int(d[14]) == len(ids), d
                rows.append(dict(seed=seed, n=len(ids), pp_ms=float(d[3]), gen_ms=float(d[4]),
                                 ids=tokens, ttft=round(1000*(times[0]-start),2), total=round(1000*elapsed,2),
                                 stream=round(1000*(times[-1]-times[0]),2), proposals=int(d[7])))
                print(name,len(ids),seed,d[3],d[4],tokens[:2],flush=True)
            print("QUIT", file=p.stdin, flush=True)
            assert p.wait(timeout=45)==0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    data = buf.read_bytes()
    size = len(data)//len(rows)
    assert size > 10000 and size*len(rows)==len(data) and size%4==0
    for i, row in enumerate(rows):
        row["first"] = hashlib.sha256(data[i*size:(i+1)*size]).hexdigest()
    buf.rename(name+".f32")
    print("first",name,size,rows[1]["first"][:10],rows[-1]["first"][:10],flush=True)
    Path(name+".json").write_text(json.dumps(dict(family=family, fixed=fixed, auto=auto, rows=rows))+"\n")


if __name__=="__main__":
    for family in sys.argv[1:]:
        for fixed,auto in [(True,False),(True,True),(False,True),(False,False)]:
            name = family + ("-fixed" if fixed else "-normal") + ("-auto" if auto else "-off")
            if not Path(name+".json").exists():
                run(family,fixed,auto,name)
