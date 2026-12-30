"""Exercise an unpacked Linux CUDA worker. Use a fresh results directory on an exclusive GPU."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

MiB = 1 << 20
root = Path.cwd()
model, mode = sys.argv[1:3]
nano = model == "nano"
tag = model + "-" + mode
fixed = mode in ("fixed","recovery")
control = mode in ("control","oldchat","oldlong")
small = mode == "fallback"
tree = mode == "dflash"
long = mode in ("long","oldlong")
out = Path("results")
out.mkdir(exist_ok=True)
log = out / (tag + ".stderr")
path = Path("nano.gguf") if nano else next((root/"with-draft" if tree else root).glob("Muse*.gguf"))
exe = root / "pkg/strata-poly"
args = [str(exe), "--serve", "--model", str(path), "--auto"]
if not long:
    args += ["--max-context", "4096"]
if not nano:
    args += ["--eos-ids", "200008,200001"]
if tree:
    args += ["--muse-assets", str(root / "assets")]
if fixed:
    args.append("--deterministic")
env = {k:v for k,v in os.environ.items() if not k.startswith(("STRATA_", "POLY_NANO_"))}
env["LD_LIBRARY_PATH"] = str(exe.parent) + ":" + env.get("LD_LIBRARY_PATH","")
if control:
    if nano:
        env.update(POLY_NANO_IQ_STREAM="0", POLY_NANO_IQ_PREFILL="0")
    else:
        env.update(STRATA_MUSE_FAST_PREFILL="0")
if fixed or mode == "pressure":
    env["STRATA_POLY_MEMORY"] = "auto"

def synth(n, seed):
    return [1000 + ((i*7919 + seed*139) % 19000) for i in range(n)]

def record(**data):
    print(json.dumps(data), file=stats, flush=True)
    print(tag, {k:v for k,v in data.items() if k not in ("ids","args")}, flush=True)

def request(case, ids, count, stop=None):
    assert len(ids)+count <= context
    t0 = time.monotonic()
    print(f"GEN {count} temperature=0 " + ",".join(map(str,ids)), file=p.stdin, flush=True)
    tokens, ttft, stopped = [], None, None
    for line in p.stdout:
        if line.startswith("T "):
            if not tokens:
                ttft = round(1000*(time.monotonic()-t0),2)
            tokens.append(int(line.split()[1]))
        if stopped is None and ((stop == "pp" and line.startswith("RESUME ")) or
                                (stop == "tg" and len(tokens) == 4)):
            if stop == "pp":
                time.sleep(.075)
            stopped = time.monotonic()
            print("STOP", file=p.stdin, flush=True)
        if line.startswith("DONE "):
            t1 = time.monotonic()
            d = line.split()
            record(case=case, n=len(ids), limit=count, generated=int(d[1]), ids=tokens,
                   ttft=ttft, wall=round(1000*(t1-t0),2), pp=float(d[3]), tg=float(d[4]),
                   reused=int(d[8]), read=int(d[14]), reason=d[5], proposed=int(d[7]),
                   stop_ms=round(1000*(t1-stopped),2) if stopped else None)
            assert int(d[1]) == len(tokens) and int(d[2]) == len(ids), line
            if stop:
                assert stopped and d[5] == "cancel" and len(tokens)<count, line
            else:
                assert d[5] in ("length","stop") and 0<len(tokens)<=count, line
                assert int(d[8])+int(d[14])==len(ids), line
            return tokens
        if line.startswith(("ERR","BAD")):
            raise RuntimeError(line)
    raise RuntimeError("exited without DONE")

def dialog():
    from tools import muse_prompt as muse
    from terminal.tools import nemochonk as nc
    tokenizer = muse.Tokenizer.from_gguf(path)
    if not nano:
        md = muse.GGUFFile(path).metadata
        with tempfile.TemporaryDirectory() as tmp:
            j = Path(tmp)/"chat.jinja"
            j.write_text(md["tokenizer.chat_template"])
            template = muse.ChatTemplate(j).template
        bos = md["tokenizer.ggml.tokens"][md["tokenizer.ggml.bos_token_id"]]
    history = []
    ledger = "\n".join(f"Item {i:03d} is assigned to dock {i%7+1}." for i in range(660 if long else 200))
    qs = [ledger+"\nReply with only the dock number for item 037.",
          "Which dock is item 145 assigned to? Return just the number.",
          "Repeat the first dock number you gave me. Return just the number."]
    for i, question in enumerate(qs):
        if nano:
            ids = nc.prompt_ids(tokenizer,question,history=history)
        else:
            messages = [dict(role=role,content=text) for pair in history
                        for role,text in zip(("user","assistant"), pair)]
            messages.append(dict(role="user",content=question))
            text = template.render(messages=messages,add_generation_prompt=True,bos_token=bos,
                                   current_date="2026-12-30",reasoning_effort="low")
            ids = tokenizer.encode(text,parse_special=True)
        tokens = request("turn"+str(i+1),ids,384)
        if nano:
            reply=nc.Reply(tokenizer)
            answer="".join(reply.push(t) for t in tokens)
        else:
            answer=muse.answer(tokenizer.decode(tokens))
        record(case="answer"+str(i+1),reply=answer,expected=("3","6","3")[i])
        if not answer:
            break
        history.append((question,answer.strip()))

def pressure(reference, sample):
    # Allocate only on the dedicated rented GPU. Reset the auxiliary context
    # before requesting recovery, including on an exception.
    cuda=ct.CDLL("libcudart.so.13")
    free,total,buf=ct.c_size_t(),ct.c_size_t(),ct.c_void_p()
    def available():
        assert cuda.cudaMemGetInfo(ct.byref(free),ct.byref(total))==0
        return free.value//MiB
    before=available()
    alloc=max(0,before-(1200 if nano else 620))
    try:
        if alloc:
            assert cuda.cudaMalloc(ct.byref(buf),ct.c_size_t(alloc*MiB))==0
        low=available()
        time.sleep(2.4)
        record(case="vram",before=before,allocated=alloc,low=low,idle=available())
        if not nano and mode == "pressure":
            # A repeated prompt can leave only one row for prefill in Muse.
            # Use two untouched prompts with references from ordinary Auto.
            ref = {r["case"]:r for r in map(json.loads,(out/"muse-auto.jsonl").read_text().splitlines())}
            sample = synth(1025,2)
            reference = ref["fresh2"]["ids"]
        result=request("constrained",sample,64)
        record(case="pressure-match",match=result==reference)
    finally:
        if buf.value:
            assert cuda.cudaFree(buf)==0
        assert cuda.cudaDeviceReset()==0
    time.sleep(7.5)
    if not nano and mode == "pressure":
        sample = synth(1025,3)
        reference = ref["fresh3"]["ids"]
    recovered=request("released",sample,64)
    record(case="release-match",match=recovered==reference)

def fail_timeout(*_):
    raise TimeoutError(tag)

signal.signal(signal.SIGALRM,fail_timeout)
signal.alarm(300)
start=time.monotonic()
with log.open("x") as err, (out/(tag+".jsonl")).open("x") as stats:
    if mode=="recovery":
        cuda=ct.CDLL("libcudart.so.13")
        buf=ct.c_void_p()
        assert cuda.cudaMalloc(ct.byref(buf),ct.c_size_t(768*MiB))==0
    p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                       text=True,env=env)
    try:
        for line in p.stdout:
            if line.startswith("READY "):
                context=int(line.split()[1])
                break
        else:
            raise RuntimeError(log.read_text()[-600:])
        record(case="startup",args=args,context=context,ready_ms=round(1000*(time.monotonic()-start)))
        sample=synth(1024+int(not nano),1)
        if mode=="recovery":
            time.sleep(2.2)
            a=request("reserve-low",sample,64)
            assert cuda.cudaFree(buf)==0 and cuda.cudaDeviceReset()==0
            time.sleep(8)
            b=request("reserve-restored",sample,64)
            record(case="recovery-match",match=a==b)
        if mode in ("control","auto"):
            request("warm",synth(256+int(not nano),0),16)
            for i in (1,2,3):
                request("fresh"+str(i),synth(len(sample),i),64)
            request("boundary",synth(2049,4),128)
        if mode in ("auto","fixed","fallback"):
            a=request("baseline",sample,64)
            request("cancel-prefill",synth(3600,17),160,"pp")
            b=request("after-prefill",sample,64)
            request("cancel-decode",synth(1027,18),160,"tg")
            c=request("after-decode",sample,64)
            record(case="cancel-match",match=a==b==c)
            if fixed:
                pressure(a,sample)
        if mode=="pressure":
            pressure(request("before",sample,64) if nano else None,sample)
        if mode in ("auto","long","dflash","fallback","oldchat","oldlong"):
            dialog()
        print("QUIT",file=p.stdin,flush=True)
        assert p.wait(timeout=45)==0
        record(case="exit",rc=p.returncode)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
