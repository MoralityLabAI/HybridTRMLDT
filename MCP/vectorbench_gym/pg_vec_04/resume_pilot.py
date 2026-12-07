"""Resume only a PG-VEC-04 public pilot interrupted between worker receipts.
Uses the unmodified worker, resource settings and aggregation functions. The
original interrupted supervisor and unreceipted files are retained separately.
"""
import argparse, json, shutil, sys
from pathlib import Path
from run_pilot import ROOT, digest, atomic, worker, aggregate, snapshot

def main():
    p=argparse.ArgumentParser(); p.add_argument('folder',type=Path);p.add_argument('--batch',type=int,default=2); a=p.parse_args()
    out=a.folder.resolve(); sp=out/'supervisor.json'; s=json.loads(sp.read_text())
    assert s['mode']=='pilot' and s['status']=='STARTED'
    assert s['source_sha256']==digest(ROOT/'MCP/vectorbench_gym/pilot04.py') and s['supervisor_sha256']==digest(ROOT/'run_pilot.py') and s['freeze_sha256']==digest(ROOT/'reference/pg_vec_03_freeze.json')
    old=out/'interrupted';old.mkdir(exist_ok=True)
    if not (old/'supervisor.json').exists(): shutil.copy2(sp,old/'supervisor.json')
    rs=[]
    for j,(name,_) in zip(s['jobs'],s['plan']):
        assert j['job']==name and j['status']=='COMPLETE'
        f=out/f'{name}.json'; assert digest(f)==j['receipt_sha256'];rs.append(json.loads(f.read_text()))
    for name,args in s['plan'][len(rs):len(rs)+a.batch]:
        receipt=out/f'{name}.json'; log=out/f'{name}.log'
        for file in (receipt,log):
            if file.exists():
                dest=old/file.name; i=0
                while dest.exists():i+=1;dest=old/f'{i}_{file.name}'
                shutil.move(file,dest)
        result=worker(args+['--out',str(receipt),'--reps','3','--block-size','64'],log,s['rss_watchdog_mib'],s['seconds_per_job']);result['job']=name
        if result['status']=='COMPLETE' and receipt.is_file():
            r=json.loads(receipt.read_text());rs.append(r);result.update(receipt_sha256=digest(receipt),worker_peak_rss_mib=r['peak_rss_mib'],docs=r['docs'],queries=r['queries'])
        elif result['status']=='COMPLETE':result['status']='MISSING_RECEIPT'
        s['jobs'].append(result);atomic(sp,s); print(name,result['status'],result['wall_s'],flush=True)
        if result['status']!='COMPLETE': break
    complete=len(rs)==len(s['plan']); failed=any(j['status']!='COMPLETE' for j in s['jobs'])
    peak=max(max(j.get('worker_peak_rss_mib',0),j['sampled_peak_rss_mib']) for j in s['jobs'])
    s.update(status='COMPLETE' if complete else ('INCOMPLETE' if failed else 'STARTED'),peak_rss_mib=peak,memory_guidance='LOCAL_OK_FOR_MEASURED_WORKLOAD' if complete and peak<=.7*s['rss_watchdog_mib'] else 'PROFILE_OR_ESCALATE',cloud_recommendation_mib=max(8192,2**((int(max(peak,1)*2)-1).bit_length())),aggregate=aggregate(rs),resume_note='Supervisor session interrupted after four completed roots; resumed sequentially with unchanged worker and settings.')
    if complete:
        m=s['aggregate'];saving=1-m['router04']['total_query_cpu_s']/m['neural2']['total_query_cpu_s'];s['engineering_gates']=dict(ndcg_ge_53=m['router04']['ndcg']>=.53,exact_ge_90=m['router04']['exact_ndcg']>=.90,median_le_2_5=m['router04']['median_cpu_ms']<=2.5,total_cpu_saving_ge_20=saving>=.20,total_cpu_saving=saving,verdict='PUBLIC_PILOT_ONLY')
    atomic(sp,s);return int(failed)
if __name__=='__main__': raise SystemExit(main())
