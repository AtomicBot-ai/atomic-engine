import json, subprocess as sp, os, time, sys, hashlib, traceback, urllib.request as http
from pathlib import Path
sys.path.insert(0,'poly/terminal/tools')
from nemochonk import Tokenizer, prompt_ids
clock=time.perf_counter
model='NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf'
tok=Tokenizer.from_gguf(model)
def prompt(n,i):
    text=['Harbor','Station','Market','Cinema','Museum','Garden','Airport'][i]
    task=f'{text} operations, day {i+1}. Review the following log.\n'
    last='\nWrite a detailed 900 word report in English on the patterns in these records, with examples, a table, and five practical recommendations.'
    ids=prompt_ids(tok,task)
    suffix=tok.encode(last)+ids[-1:]
    body=tok.encode(''.join(f'{text} sector {(j+i)%17}, hour {j%24}, visitors {j*11%137}, queue {j*23%31} minutes.\n' for j in range(270)))
    r=ids[:-1]+body[:n-len(ids)+1-len(suffix)]+suffix
    assert len(r)==n
    return r
def req(path,d=None):
    return http.urlopen('http://127.0.0.1:18380/'+path,data=json.dumps(d).encode() if d else None,timeout=240)
def run(engine):
    llama=engine=='llama'
    args={'poly':'bp/strata-poly --serve --model NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf --auto --max-context 8192 --no-draft --answer-reserve 0',
          'strata':'bu/strata-nemochonk --model NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf --serve --ctx 8192 --mtp 0 --lookup 0 --expert-profile off',
          'llama':'llama/llama-server -m NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf -c 8192 -np 1 --host 127.0.0.1 --port 18380 --device CUDA0 --fit on -lv 4 --cache-ram 0 --no-warmup'}[engine].split()
    print(args,flush=True)
    log=open(engine+'.stderr','w')
    env=os.environ.copy()
    if llama: env['LD_LIBRARY_PATH']=str(Path('llama').resolve())+':'+env.get('LD_LIBRARY_PATH','')
    p=sp.Popen(args,stdin=sp.PIPE,stdout=log if llama else sp.PIPE,stderr=log,text=True,env=env)
    try:
        if llama:
            for _ in range(600):
                if p.poll()!=None: raise RuntimeError(p.returncode)
                try:
                    if req('health').status==200:break
                except OSError:time.sleep(.25)
            else: raise TimeoutError()
        else:
            for l in p.stdout:
                print(l.strip(),flush=True)
                if l.startswith('READY '):break
            else: raise RuntimeError(p.wait())
        for i,n in enumerate([128,512,512,512,4096,4096,4096]):
            ids=prompt(n,i)
            count=128 if i else 16
            out=[]
            if llama:
                data=dict(prompt=ids,n_predict=count,temperature=0,cache_prompt=False,stream=True,return_tokens=True,seed=42)
                start=clock()
                with req('completion',data) as stream:
                    for line in stream:
                        if not line.startswith(b'data: '):continue
                        d=json.loads(line[6:])
                        if d.get('stop'):break
                        if not out:first=clock()
                        out.extend(d.get('tokens',[]))
                        end=clock()
                t=d['timings']
                pp,dt,ng,used=t['prompt_ms'],t['predicted_ms'],t['predicted_n'],t['prompt_n']
                raw=t
                if not out:raise RuntimeError(str(d)[:600])
            else:
                cmd=f'GEN {count} temperature=0 '+','.join(map(str,ids))+'\n'
                start=clock()
                p.stdin.write(cmd);p.stdin.flush()
                for l in p.stdout:
                    if l.startswith('T '):
                        if not out:first=clock()
                        out.append(int(l.split()[1]))
                        end=clock()
                    elif l.startswith('DONE '):break
                    elif l.startswith('ERR'):raise RuntimeError(l)
                else:raise RuntimeError(p.poll())
                f=l.split()
                ng,used,pp,dt=int(f[1]),int(f[2])-int(f[8]),float(f[3]),float(f[4])
                raw=l.strip()
            assert ng==len(out) and used==n,(ng,len(out),used,n,raw)
            result=dict(engine=engine,case=i,n=n,generated=ng,prompt_hash=hashlib.sha256(str(ids).encode()).hexdigest(),ttft_ms=1000*(first-start),wall_tps=(ng-1)/(end-first),pp_tps=n*1000/pp,tg_tps=(ng-1)*1000/dt,stats=raw,output=out)
            print(engine,i,n,ng,*[round(result[k],2) for k in ('ttft_ms','pp_tps','tg_tps','wall_tps')],flush=True)
            with open(engine+'.jsonl','a') as file: print(json.dumps(result),file=file)
    finally:
        if not llama and p.poll() is None:
            try:p.stdin.write('QUIT\n');p.stdin.flush();p.wait(5)
            except (OSError,sp.TimeoutExpired): pass
        if p.poll() is None:p.terminate()
        try:p.wait(8)
        except sp.TimeoutExpired:p.kill();p.wait()
for engine in sys.argv[1:]:
    try:run(engine)
    except Exception:traceback.print_exc()
