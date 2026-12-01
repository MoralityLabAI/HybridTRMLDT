import { make, planner, runPolicy, check } from "./planner.mjs";

/* PG03-E: train-only fit, development-selected regularization, fixed planning price. */
const ARMS=["stop","greedy","two_step","two_macro","oracle"];
const PRICE_SCAN=1/100000,PRICE_ACTION=1/5000;
function features(t){
 let scans=0;const values=t.gain,n=t.n,N=values.length;
 let sum=0,pos=0,abs=0;for(const x of values){scans++;sum+=x;pos+=Math.max(0,x);abs+=Math.abs(x);}
 let one=0,twomax=0;
 for(let j=0;j<n;j++){
  let s0=0,s1=0;for(let s=0;s<N;s++){scans++;if((s>>j)&1)s1+=values[s];else s0+=values[s];}
  one=Math.max(one,(Math.max(0,s0)+Math.max(0,s1)-Math.max(0,sum))/N-t.cost[j]);
  for(let k=j+1;k<n;k++){let ss=[0,0,0,0];for(let s=0;s<N;s++){scans++;ss[((s>>j)&1)*2+((s>>k)&1)]+=values[s];}twomax=Math.max(twomax,(ss.reduce((a,b)=>a+Math.max(0,b),0)-Math.max(0,sum))/N-t.cost[j]-t.cost[k]);}
 }
 const c=t.cost.reduce((a,b)=>a+b,0),prior=Math.max(0,sum)/N,perfect=pos/N;
 const x=[1,n/7,t.h/7,t.h/n,Math.log2(N)/7,c/(4*n),Math.min(...t.cost)/4,abs/N/60,sum/N/60,prior/60,perfect/60,(perfect-prior)/60,one/60,twomax/60,Math.max(0,perfect-prior-c)/60,Number(t.h===n),Math.pow(3,n)/2187];
 return {x,scans};
}
function armResults(t){
 const out={};for(const a of ARMS){const p=planner(t,a),r=runPolicy(t,p),net=r.net/r.denominator,cost=p.work.gain_scans*PRICE_SCAN+p.work.action_evals*PRICE_ACTION;out[a]={net,objective:net-cost,cost,scans:p.work.gain_scans,actions:p.work.action_evals,probes:r.probes/r.denominator};}
 return out;
}
function fitRidge(rows,arm,lambda){
 const D=rows[0].f.x.length,A=Array.from({length:D},()=>Array(D+1).fill(0));
 for(const r of rows){const x=r.f.x,y=r.arms[arm].objective;for(let j=0;j<D;j++){for(let k=0;k<D;k++)A[j][k]+=x[j]*x[k];A[j][D]+=x[j]*y;}}
 for(let j=0;j<D;j++)A[j][j]+=lambda;
 for(let j=0;j<D;j++){let pivot=j;for(let k=j+1;k<D;k++)if(Math.abs(A[k][j])>Math.abs(A[pivot][j]))pivot=k;[A[j],A[pivot]]=[A[pivot],A[j]];const d=A[j][j];check(Math.abs(d)>1e-12,"singular");for(let k=j;k<=D;k++)A[j][k]/=d;for(let k=0;k<D;k++)if(k!==j){const a=A[k][j];for(let l=j;l<=D;l++)A[k][l]-=a*A[j][l];}}
 return A.map(a=>a[D]);
}
function pred(weights,x){return weights.reduce((a,b,j)=>a+b*x[j],0);}
function select(weights,x){return ARMS.slice().sort((a,b)=>pred(weights[b],x)-pred(weights[a],x)||ARMS.indexOf(a)-ARMS.indexOf(b))[0];}
function makeRows(split,n){return Array.from({length:n},(_,i)=>{const t=make(split,i+20000);return {root:t.root,family:t.family,f:features(t),arms:armResults(t)};});}
function allocationBench(){
 const train=makeRows("train",384),dev=makeRows("dev",96),test=makeRows("test",384);
 let chosen=null,devTrials=[];
 for(const lambda of [.01,.1,1,10]){const weights=Object.fromEntries(ARMS.map(a=>[a,fitRidge(train,a,lambda)])),score=dev.reduce((s,r)=>s+r.arms[select(weights,r.f.x)].objective-r.f.scans*PRICE_SCAN,0)/dev.length;devTrials.push({lambda,score});if(!chosen||score>chosen.score)chosen={lambda,score,weights};}
 const summary={},rows=[];
 for(const r of test){const optimal=ARMS.slice().sort((a,b)=>r.arms[b].objective-r.arms[a].objective)[0],learned=select(chosen.weights,r.f.x),row={root:r.root,family:r.family,optimal,learned,arms:r.arms};
 for(const method of [...ARMS,"learned","menu_oracle"]){const arm=method==="learned"?learned:method==="menu_oracle"?optimal:method,rec=r.arms[arm],featuresCost=method==="learned"?r.f.scans*PRICE_SCAN:0,z=summary[method]??={n:0,net:0,priced_utility:0,planner_scans:0,feature_scans:0,planner_actions:0,probe_count:0,optimal_menu_choice:0,chosen:{}};
 z.n++;z.net+=rec.net;z.priced_utility+=rec.objective-featuresCost;z.planner_scans+=rec.scans;z.feature_scans+=method==="learned"?r.f.scans:0;z.planner_actions+=rec.actions;z.probe_count+=rec.probes;z.optimal_menu_choice+=Number(arm===optimal);z.chosen[arm]=(z.chosen[arm]||0)+1;
 }rows.push(row);}
 for(const v of Object.values(summary))for(const k of ["net","priced_utility","planner_scans","feature_scans","planner_actions","probe_count"])v["mean_"+k]=v[k]/v.n;
 return {train:train.length,dev:dev.length,test:test.length,price:{gain_scan:PRICE_SCAN,action_eval:PRICE_ACTION},devTrials,fitted:chosen,summary,rows,scope:"ridge selector uses public gain table; feature scans charged, sorting, fit, JS runtime and model inference time not priced. Menu oracle is hindsight selection bound, not deployable. No native neural model evaluated."};
}

export { allocationBench, features, armResults, fitRidge, select };
