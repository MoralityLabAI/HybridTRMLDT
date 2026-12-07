"""Real stdio integration smoke; public fixture roots are intentionally not secret."""
import argparse,json,os,subprocess,sys,threading,time
import psutil
from pathlib import Path

def main(out):
    out=Path(out);out.mkdir(exist_ok=False);cfg=out/'public_fixture_config.json';cfg.write_text(json.dumps(dict(train=[4601],dev=[4602],hidden=[4603],budget=384)))
    receipt=out/'episode.json';proc=subprocess.Popen([sys.executable,'-m','pg12.episode','--evaluator-config',str(cfg),'--receipt',str(receipt)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))
    transcript=[]; peak=[0]; stopped=threading.Event(); reason=[]; started=time.monotonic()
    def monitor():
        while not stopped.is_set() and proc.poll() is None:
            try:peak[0]=max(peak[0],psutil.Process(proc.pid).memory_info().rss)
            except psutil.NoSuchProcess:break
            if peak[0]>2048*2**20 or time.monotonic()-started>120:
                reason.append('RSS_OR_TIME_LIMIT');proc.kill();break
            stopped.wait(.05)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        def rpc(method,params=None):
            req=dict(jsonrpc='2.0',id=len(transcript)+1,method=method,params=params or {});proc.stdin.write(json.dumps(req)+'\n');proc.stdin.flush();resp=json.loads(proc.stdout.readline());assert resp['id']==req['id'];transcript.append(dict(request=req,response=resp));return resp['result']
        def call(name,**args):
            r=rpc('tools/call',dict(name=name,arguments=args));return r['isError'],json.loads(r['content'][0]['text']) if not r['isError'] else r['content'][0]['text']
        assert rpc('initialize')['protocolVersion']=='2025-06-18';assert len(rpc('tools/list')['tools'])==5
        assert not call('describe')[0];assert call('submit',candidate_id='blend')[0]
        err,fit=call('fit',family='blend');assert not err
        assert call('fit',family='blend')[1]==fit
        err,dev=call('evaluate',candidate_id='blend');assert not err
        assert call('evaluate',candidate_id='blend')[1]==dev
        # Fit an additional control but do not evaluate it; remaining units reserved for submit.
        assert not call('fit',family='bm25')[0];assert call('fit',family='graph')[0]
        err,sub=call('submit',candidate_id='blend');assert not err and 0<=sub['score']<=1
        assert call('submit',candidate_id='blend')[0];assert call('evaluate',candidate_id='bm25')[0]
        err,status=call('status');assert not err and status['closed'] and status['spent']==384 and status['remaining']==0
        assert 'hidden' not in json.dumps(sub) and 'roots' not in json.dumps(status)
    finally:
        proc.stdin.close();exit_code=proc.wait(timeout=30);stopped.set();thread.join();proc.stdout.close()
        (out/'watchdog.json').write_text(json.dumps(dict(status='COMPLETE' if exit_code==0 and not reason else 'FAILED',exit=exit_code,peak_rss_mib=peak[0]/2**20,watchdog_mib=2048,reason=reason,wall_s=time.monotonic()-started),indent=2)+'\n')
        assert exit_code==0 and not reason
        (out/'transcript.json').write_text(json.dumps(transcript,indent=2)+'\n')
    r=json.loads(receipt.read_text());assert r['status']=='SUBMITTED' and r['spent']==384 and [e['kind'] for e in r['events']]==['fit','evaluate','fit','submit'];print(json.dumps(r,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args().out)
