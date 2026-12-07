"""Single CPU worker, sampled RSS watchdog and durable receipt."""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
import psutil

def main():
    p=argparse.ArgumentParser();p.add_argument('--log',required=True);p.add_argument('--receipt',required=True);p.add_argument('--rss-mib',type=int,default=2048);p.add_argument('--seconds',type=int,default=600);p.add_argument('cmd',nargs=argparse.REMAINDER);a=p.parse_args();cmd=a.cmd[1:] if a.cmd[0]=='--' else a.cmd
    assert a.rss_mib>0 and a.seconds>0 and cmd
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1');peak=0;start=time.monotonic();why=None
    with open(a.log,'w') as log:
        proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while proc.poll() is None:
                try:peak=max(peak,psutil.Process(proc.pid).memory_info().rss)
                except psutil.NoSuchProcess:pass
                if peak>a.rss_mib*2**20:why='RSS_WATCHDOG';break
                if time.monotonic()-start>a.seconds:why='TIMEOUT';break
                time.sleep(.05)
        finally:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            proc.wait()
    r=dict(status=why or ('COMPLETE' if proc.returncode==0 else 'FAILED'),exit=proc.returncode,peak_rss_mib=peak/2**20,watchdog_mib=a.rss_mib,wall_s=time.monotonic()-start,cmd=cmd);path=Path(a.receipt);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(path);return int(r['status']!='COMPLETE')
if __name__=='__main__':raise SystemExit(main())
