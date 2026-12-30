from pathlib import Path
import json
import statistics
import sys

for root in map(Path, sys.argv[1:]):
    for path in sorted(root.glob("*-off.json")):
        other = path.with_name(path.name.replace("-off.", "-auto."))
        if not other.exists():
            continue
        a, b = [json.loads(p.read_text())["rows"] for p in (path, other)]
        if [(r["n"],r["seed"]) for r in a] != [(r["n"],r["seed"]) for r in b]:
            raise ValueError("unpaired")
        print(root.name,path.name,"pairs",len(a),"first matches",sum(x["first"]==y["first"] for x,y in zip(a,b)),
              "ID matches",sum(x["ids"]==y["ids"] for x,y in zip(a,b)))
        if "fixed" in path.name:
            for rows in [a,b]:
                assert all(rows[1][k] == rows[-1][k] for k in ("first","ids")), "repeat changed"
        for n in (a[1]["n"],a[4]["n"]):
            def metrics(rows):
                subset = [r for r in rows[:5] if r["n"]==n]
                return [statistics.median(r["n"]*1000/r["pp_ms"] for r in subset)] + [
                    statistics.median(r[k] for r in subset) for k in ("ttft","total","gen_ms")]
            x, y = metrics(a), metrics(b)
            print(n,*([round(m,1) for m in r] for r in (x,y)),f"{100*(y[0]/x[0]-1):+.1f}%")
