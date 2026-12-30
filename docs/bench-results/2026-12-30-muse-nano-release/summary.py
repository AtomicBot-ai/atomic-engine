"""Print paired worker times, cancellation and memory events from saved RC traces."""
import json
from pathlib import Path
from statistics import median
import sys

def requests(path):
    return {r["case"]: r for r in map(json.loads, path.read_text().splitlines())}

def compare(path):
    a = requests(path)
    b = requests(path.with_name(path.name.replace("-control","-auto")))
    keys = ["fresh1","fresh2","fresh3"]
    print(path.stem, "control -> Auto")
    for run in (a,b):
        for k in keys:
            assert run[k]["read"] == run[k]["n"] and not run[k]["reused"]
        print("1K median pp tok/s, first ms, end ms, decode ms:",
              round(median(run[k]["n"]*1000/run[k]["pp"] for k in keys),1),
              *(round(median(run[k][field] for k in keys),1) for field in ("ttft","wall","tg")))
        r=run["boundary"]
        print(r["n"],round(r["n"]*1000/r["pp"],1), r["ttft"], r["wall"])
    for k in ["warm",*keys,"boundary"]:
        x,y=a[k]["ids"],b[k]["ids"]
        if x!=y:
            print("different", k, len(x),len(y),"first position",
                  next((i for i,(l,r) in enumerate(zip(x,y),1) if l!=r), min(len(x),len(y))+1))
        else:
            print("matched", k, len(x))

for folder in map(Path,sys.argv[1:]):
    for path in sorted(folder.glob("*-control.jsonl")):
        compare(path)
    for path in sorted(folder.glob("*.jsonl")):
        run=requests(path)
        print(path.stem,len([v for v in run.values() if "ids" in v]), "exit",run.get("exit",{}).get("rc"))
        for r in run.values():
            if "stop_ms" in r and r["stop_ms"] is not None:
                print(r["case"],r["reason"],r["stop_ms"],r["read"],r["generated"])
            if "reply" in r or "match" in r or r["case"]=="vram":
                print(r)
        for line in path.with_suffix(".stderr").read_text().splitlines():
            if line.startswith("POLY_MEMORY "):
                s=json.loads(line[12:])
                if "operation" in s:
                    print(s["phase"],s["operation"],{k:s.get(k) for k in
                          ("gpu_stage","gpu_free","gpu_reserve","gpu_stage_retired")})
