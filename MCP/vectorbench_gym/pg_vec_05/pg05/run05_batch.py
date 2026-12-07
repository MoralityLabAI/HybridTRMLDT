"""CPU pilot worker watchdog. Linux/WSL2; use container/cgroup for hard RSS cap."""
import argparse,json,os,signal,subprocess,sys,time,hashlib
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('pilot','scale','natural','smoke'),default='pilot');p.add_argument('--beir',type=Path);p.add_argument('--limit',type=int,default=0);p.add_argument('--rss-mib',type=int,default=2048);p.add_argument('--seconds',type=int,default=300);p.add_argument('--reps',type=int,default=3);p.add_argument('--cache-mib',type=int,default=32);a=p.parse_args()
    assert min(a.rss_mib,a.seconds,a.reps)>0 and a.limit>=0 and a.cache_mib>=0
    f=json.loads((ROOT/'pg05/freeze.json').read_text()); assert digest(ROOT/'MCP/vectorbench_gym/pilot05.py')==f['source_sha256']
    if a.mode=='pilot':plan=[(r,1008,0) for r in f['audit_roots']];assert a.reps==f['reps'] and a.cache_mib==f['cache_mib']
    elif a.mode=='scale':plan=[(1901,n,8) for n in (1008,10000,100000)]
    elif a.mode=='natural':assert a.beir is not None;plan=[(1902,1008,a.limit)]
    else:plan=[(1903,1008,8)]
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);jobs=[]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1')
    for r,n,k in plan:
        name=str(n) if a.mode=='scale' else str(r);path=out/f'{name}.json';log=out/f'{name}.log';cmd=[sys.executable,'-m','MCP.vectorbench_gym.pilot05','--root',str(r),'--docs',str(n),'--limit',str(k),'--reps',str(a.reps),'--cache-mib',str(a.cache_mib),'--out',str(path)]
        if a.mode=='natural':cmd+=['--beir',str(a.beir.resolve())]
        peak=0;start=time.monotonic();why=None
        with log.open('w') as fp:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    try:
                        ps=psutil.Process(proc.pid);rss=ps.memory_info().rss
                        for ch in ps.children(recursive=True):
                            try:rss+=ch.memory_info().rss
                            except psutil.NoSuchProcess:pass
                        peak=max(peak,rss)
                    except psutil.NoSuchProcess:pass
                    if peak>a.rss_mib*2**20:why='RSS_WATCHDOG';break
                    if time.monotonic()-start>a.seconds:why='TIMEOUT';break
                    time.sleep(.05)
            finally:
                if proc.poll() is None:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                proc.wait()
        status=why or ('COMPLETE' if proc.returncode==0 and path.is_file() else 'FAILED');jobs.append(dict(job=name,status=status,exit=proc.returncode,peak_sampled_mib=peak/2**20,wall_s=time.monotonic()-start,receipt_sha256=digest(path) if path.exists() else None));tmp=out/'supervisor.tmp';tmp.write_text(json.dumps(dict(mode=a.mode,planned=len(plan),rss_mib=a.rss_mib,jobs=jobs,status='COMPLETE' if len(jobs)==len(plan) and status=='COMPLETE' else 'INCOMPLETE'),indent=2)+'\n');tmp.replace(out/'supervisor.json');print(jobs[-1],flush=True)
        if status!='COMPLETE':return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
