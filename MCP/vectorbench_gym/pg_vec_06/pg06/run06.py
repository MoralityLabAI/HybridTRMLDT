"""Run frozen PG06 workers under sampled RSS watchdog; resumable per receipt."""
import argparse, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1]
F=json.loads((ROOT/'pg06/freeze.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(lane,start,count):
    assert sha(ROOT/'MCP/vectorbench_gym/pilot06.py')==F['source_sha256']
    if lane=='audit':plan=[(r,1008,F['reps'],0,False) for r in F['audit_roots']]
    elif lane=='long':plan=[(r,1008,F['long_reps'],0,True) for r in F['long_roots']]
    else:plan=[(F['scale_root'],n,F['scale_reps'],F['scale_limit'],False) for n in F['scale_docs']]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    out=ROOT/'pg06'/lane;out.mkdir(exist_ok=True)
    for root,n,reps,limit,long in plan[start:start+count]:
        stem=str(n if lane=='scale' else root);p=out/(stem+'.json');log=out/(stem+'.log');receipt=out/(stem+'.watchdog.json')
        assert not p.exists() and not receipt.exists(),p
        cmd=[sys.executable,'-m','MCP.vectorbench_gym.pilot06','--root',str(root),'--docs',str(n),'--reps',str(reps),'--limit',str(limit),'--out',str(p)]+(['--long'] if long else [])
        t=time.monotonic();peak=0;why=None
        with log.open('w') as fp:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    try:peak=max(peak,psutil.Process(proc.pid).memory_info().rss)
                    except psutil.NoSuchProcess:pass
                    if peak>F['watchdog_mib']*2**20:why='RSS_WATCHDOG';break
                    if time.monotonic()-t>120:why='TIMEOUT';break
                    time.sleep(.05)
            finally:
                if proc.poll() is None:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                proc.wait()
        ok=why is None and proc.returncode==0 and p.exists();r=dict(status='COMPLETE' if ok else why or 'FAILED',returncode=proc.returncode,peak_sampled_mib=peak/2**20,wall_s=time.monotonic()-t,receipt_sha256=sha(p) if p.exists() else None);receipt.write_text(json.dumps(r,indent=2)+'\n');print(lane,stem,r,flush=True)
        if not ok:return 1
    return 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',choices=('audit','long','scale'));p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=1);a=p.parse_args();raise SystemExit(run(a.lane,a.start,a.count))
