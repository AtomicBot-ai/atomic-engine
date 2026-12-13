"""Check CUDA or paged Metal slot handoff and continuation on a small synthetic GGUF."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def check(engine, model, folder, pressure=False, cuda=False, graph=None, hot_q8=False, mtp=False, cancel=False, prefix=False):
    cmd = [engine, "--model", model, "--serve", "--max-context", "1024", "--prompt-batch", "32",
           "--no-graphs", "--no-draft", "--kv", "fp16", "--threads", "4", "--expert-swaps", "0",
           "--basinkv-index", "quest", "--basinkv-resident", "256", "--basinkv-cap", "4",
           "--basinkv-paged", "--batch", "2", "--conversation-cache-mib", "0", "--stage-mib", "8"]
    if prefix:
        cmd += ["--shared-prefix-mib", "16"]
    if mtp:
        cmd.remove("--no-draft")
        cmd += ["--window", "2", "--batch-mtp"]
    if hot_q8:
        cmd += ["--basinkv-hot-quant", "q8_0"]
    if cuda:
        cmd.remove("--basinkv-paged")
        cmd += ["--host-budget-mib", "1024", "--vram-reserve-mib", "1536"]
    if pressure:
        cmd[cmd.index("--max-context") + 1] = "4096"
        cmd[cmd.index("--prompt-batch") + 1] = "128"
        cmd[cmd.index("--basinkv-paged"):cmd.index("--basinkv-paged") + 1] = ["--basinkv-pool-mib", "1"]
    env = os.environ.copy()
    if graph:
        cmd[cmd.index("--no-graphs")] = "--basinkv-batch-graphs"
        for flag in ("STRATA_POLY_RECORD_FAIL", "STRATA_POLY_STEP_RECORD_FAIL"):
            env[flag] = "1" if graph == "fallback" else "0"
    log = folder / "worker.log"
    with log.open("w") as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               stderr=err, text=True, env=env) as proc:
        def reply(end, command=None):
            if command:
                print(command, file=proc.stdin, flush=True)
            rows = []
            for line in proc.stdout:
                row = line.split()
                if not row:
                    continue
                rows.append(row)
                if row[0] == end:
                    return rows
                require(row[0] not in ("ERR", "FATAL", "SERR"), line)
            raise RuntimeError("worker exited early")

        def request(ids, count, slot=None):
            op = "GEN" if slot is None else f"BGEN {slot}"
            hint = "prefix_at=259 " if prefix else ""
            return f"{op} {count} temperature=0 turn_at=-1 {hint}" + ",".join(map(str, ids))

        def single(ids, count, reused):
            rows = reply("DONE", request(ids, count))
            resume = next(int(r[1]) for r in rows if r[0] == "RESUME")
            answer = [int(r[1]) for r in rows if r[0] == "T"]
            require(resume == reused and len(answer) == count, (resume, answer))
            return answer

        try:
            ready = reply("READY")
            require(any("batch_slots=2" in r for r in ready), ready)
            require(any("sessions=0" in r for r in ready), ready)
            if cancel:
                a = [(13 * i + 17) % 61 + 1 for i in range(267)]
                b = [(7 * i + 2) % 60 + 1 for i in range(257)]
                first = single(a, 48, 0)
                second = single(b, 16, 0)
                rows = reply("BADM", request(a, 48, 0) + "\n" + request(b, 128, 1))
                require(rows[-1][1:] == ["0", "1"], rows)
                admitted = reply("BADM")
                require(admitted[-1][1:] == ["1", "1"], admitted)
                rows += admitted
                # Wait for the second slot to actually decode before cancelling it.
                while rows[-1][:2] != ["BT", "1"]:
                    rows += reply("BT")
                    require(not any(r[0] == "BDONE" for r in rows), rows)
                rows += reply("BDONE", "BSTOP 1")
                rows += reply("BDONE")
                done = {int(r[1]): r[2:4] for r in rows if r[0] == "BDONE"}
                require(done[0] == ["48", "length"] and done[1][1] == "cancel", done)
                initial = [int(r[1]) for r in rows if r[0] == "T"]
                require(len(initial) == 2, rows)
                survivor = initial[:1] + [int(r[2]) for r in rows if r[:2] == ["BT", "0"]]
                require(survivor == first, (survivor, first))
                restarted = reply("BADM", request(b, 16, 1))
                require(restarted[-1][1:] == ["1", "1"], restarted)
                restarted += reply("BDONE")
                got = [int(r[-1]) for r in restarted if r[0] in ("T", "BT")]
                require(got == second, (got, second))
                print("Cancelled slot 1 after", done[1][0], "tokens, matched 48 survivor and 16 restart tokens")
            elif pressure:
                # The fixture has 240 physical blocks. The second answer crosses the limit
                # with the first idle history retained. Its next step must retry just once.
                def prompt(seed, n):
                    return [(11 * i + seed) % 60 + 1 for i in range(n)]

                def batch(slot, ids, count):
                    rows = reply("BADM", request(ids, count, slot))
                    require(rows[-1][1:] == [str(slot), "1"], rows)
                    rows += reply("BDONE")
                    require(rows[-1][1:3] == [str(slot), str(count)], rows[-1])
                    return [int(r[-1]) for r in rows if r[0] in ("T", "BT")]

                tokens = prompt(3, 1919)
                expected = single(tokens, 64, 0)
                batch(0, prompt(9, 1903), 4)
                require(batch(1, tokens, 64) == expected, "changed answer on retry")
                require(log.read_text().count("reclaimed idle batch histories") == 1, "no step reclaim")
                require(len(batch(0, prompt(15, 3500), 8)) == 8, "admission after reclaim failed")
                require(log.read_text().count("reclaimed idle batch histories") == 2, "no prompt reclaim")
                print("Matched 64 tokens under pressure and admitted 3500 more after reclaim")
            else:
                a = [(13 * i + i // 5 + 7) % 63 + 1 for i in range(259)]
                b = [(11 * i + 2) % 60 + 1 for i in range(247)]
                if prefix:
                    a, b = a + [2, 4, 36, 37, 8, 11, 45], a + [59, 33, 12, 16, 14, 18, 6]
                first = single(a, 32, 0)
                follow = a + first + [2, 4, 36, 37, 8, 11, 45]
                kept = len(a) + len(first) - 1
                continuation = single(follow, 16, kept)
                second = single(b, 23, 259 if prefix else 0)
                # Queue both admissions together. Only the first pick of each is untagged.
                replies = reply("BADM", request(a, 32, 0) + "\n" + request(b, 23, 1))
                require(replies[-1][1:] == ["0", "1"], replies)
                replies += reply("BADM")
                require(replies[-1][1:] == ["1", "1"], replies)
                replies += reply("BDONE")
                replies += reply("BDONE")
                if prefix:
                    require([int(r[1]) for r in replies if r[0] == "RESUME"] == [259, 259], replies)
                initial = [int(r[1]) for r in replies if r[0] == "T"]
                require(len(initial) == 2, replies)
                for slot, expected in enumerate((first, second)):
                    got = [initial[slot]] + [int(r[2]) for r in replies if r[:2] == ["BT", str(slot)]]
                    require(got == expected, (slot, got, expected))
                require(single(follow, 16, kept) == continuation, "slot history changed on return to lead")
                refused = reply("SERR", "SAVE " + str(folder / "unsupported.bin"))
                require("--batch" in " ".join(refused[-1]), refused)
                print("Matched both slots (32, 23) and continuation (16), reused", kept)
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
                proc.wait(timeout=30)
            trace = log.read_text(errors="replace")
            print(trace[-1800:])
    require(proc.returncode == 0 and "sequences=3" in trace, trace)
    if prefix:
        require("captured 259 tokens (CoW," in trace and trace.count("mounted 259 tokens (CoW)") >= 3, trace)
    if hot_q8:
        require("Qwen35 BasinKV: hot=q8_0 " in trace, trace)
    if graph:
        launched = "CUDA batch graph launched for 2 slots" in trace
        require(launched == (graph == "replay"), trace)
        if graph == "fallback":
            require("CUDA batch capture fell back" in trace, trace)
        print("Batch capture mode", graph, "two-slot launch", launched)
    if not pressure and not cancel:
        return first, second, continuation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefix", action="store_true", help="mount one paged prefix into two active slots")
    parser.add_argument("--cancel", action="store_true", help="cancel an active second slot and restart it")
    parser.add_argument("--pressure", action="store_true", help="test idle slot reclaim with the 1-layer fixture")
    parser.add_argument("--cuda", action="store_true", help="use independent static archives on CUDA")
    parser.add_argument("--graph", choices=("replay", "fallback"), help="CUDA batch graph or forced direct fallback")
    parser.add_argument("--hot-q8", action="store_true", help="use Qwen35 Q8_0 resident rows")
    parser.add_argument("--mtp", action="store_true", help="CUDA Qwen35 draft fixture, two-row verification")
    args = parser.parse_args()
    if args.mtp and (not args.cuda or args.graph or args.hot_q8):
        parser.error("--mtp needs --cuda with direct FP16 rows")
    if args.graph and not args.cuda:
        parser.error("--graph needs --cuda")
    if args.prefix and (args.cuda or args.cancel or args.pressure):
        parser.error("--prefix requires the paged Metal handoff scenario")
    if args.cancel and args.pressure:
        parser.error("select either --cancel or --pressure")
    if args.cuda and args.pressure:
        parser.error("--pressure requires paged Metal")
    with tempfile.TemporaryDirectory() as tmp:
        check(args.engine, args.model, Path(tmp), args.pressure, args.cuda, args.graph, args.hot_q8, args.mtp, args.cancel, args.prefix)
