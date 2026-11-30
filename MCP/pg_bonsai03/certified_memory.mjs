import { make, choices, planner, prng } from "./planner.mjs";

/* PG03-C: certificate checker and identity-aware decision memory. */
function ck(x,msg="certificate rejected"){if(!x)throw Error(msg);}
function canon(t){return JSON.stringify([t.n,t.h,t.cost,t.gain]);}
function massStats(t,m,b){let mass=0,sum=0,pos=0,scans=0;for(let s=0;s<t.gain.length;s++){scans++;if((s&m)===b){mass++;sum+=t.gain[s];pos+=Math.max(0,t.gain[s]);}}return {mass,sum,pos,scans};}
function statekey(m,b,h){return [m,b,h].join(":");}
function certificate(t,depth){
 const policy=planner(t,"two_macro"),records={},actions={};
 function upper(m,b,h,d){
  const key=statekey(m,b,h);if(Object.hasOwn(records,key))return records[key].u;
  const z=massStats(t,m,b),stop=Math.max(0,z.sum),qs=choices(t,m,h);let u=stop,kind="expanded";
  if(d===0&&qs.length){kind="cut";u=Math.max(stop,z.pos-z.mass*Math.min(...qs.map(j=>t.cost[j])));}
  else for(const j of qs){const m1=m|(1<<j);u=Math.max(u,upper(m1,b,h-1,d-1)+upper(m1,b|(1<<j),h-1,d-1)-z.mass*t.cost[j]);}
  records[key]={kind,u};return u;
 }
 function lower(m,b,h){
  const key=statekey(m,b,h),a=policy.pick(m,b,h);actions[key]=a;const z=massStats(t,m,b);
  if(typeof a==="string")return a==="take"?z.sum:0;const m1=m|(1<<a);return lower(m1,b,h-1)+lower(m1,b|(1<<a),h-1)-z.mass*t.cost[a];
 }
 const u=upper(0,0,t.h,depth),l=lower(0,0,t.h);return {contract:canon(t),depth,upper:u,lower:l,gap:u-l,records,actions};
}
function verify(t,c){
 ck(c.contract===canon(t),"contract");ck(Number.isSafeInteger(c.upper)&&Number.isSafeInteger(c.lower)&&c.gap===c.upper-c.lower&&c.gap>=0,"root values");
 let scans=0,arcs=0;const visited=new Set(),used=new Set(),memo=new Map();
 function stats(m,b){const z=massStats(t,m,b);scans+=z.scans;return z;}
 function upper(m,b,h){
  const k=statekey(m,b,h);if(memo.has(k))return memo.get(k);const r=c.records[k];ck(r&&Number.isSafeInteger(r.u),"missing upper record");visited.add(k);const z=stats(m,b),q=choices(t,m,h),stop=Math.max(z.sum,0);ck(r.u>=stop,"stop");
  if(r.kind==="cut"){ck(q.length>0,"cut at terminal");ck(r.u>=Math.max(stop,z.pos-z.mass*Math.min(...q.map(j=>t.cost[j]))),"bad cut");}
  else{ck(r.kind==="expanded","record kind");for(const j of q){arcs++;const mm=m|(1<<j);ck(r.u>=upper(mm,b,h-1)+upper(mm,b|(1<<j),h-1)-z.mass*t.cost[j],"Bellman inequality");}}
  memo.set(k,r.u);return r.u;
 }
 // Independent feasibility check: replay the submitted policy on every latent completion.
 let lower=0;for(let s=0;s<t.gain.length;s++){let m=0,b=0,h=t.h,cost=0;for(;;){const k=statekey(m,b,h);ck(Object.hasOwn(c.actions,k),"missing policy action");const a=c.actions[k];used.add(k);
   if(typeof a==="string"){ck(["take","decline"].includes(a),"bad terminal");lower+=(a==="take"?t.gain[s]:0)-cost;break;}
   ck(Number.isInteger(a)&&choices(t,m,h).includes(a),"illegal query");cost+=t.cost[a];m|=1<<a;b|=s&(1<<a);h--;}
 }
 ck(upper(0,0,t.h)===c.upper&&lower===c.lower&&visited.size===Object.keys(c.records).length&&used.size===Object.keys(c.actions).length,"root/extra records");
 return {gap:c.gap,upper:c.upper,lower,states:visited.size,policy_states:used.size,scans,arcs};
}
function proofBench(n=96){
 const totals={},rows=[];let negative=0;
 for(let i=0;i<n;i++){const t=make("test",i+10000),p=planner(t),opt=p.value(0,0,t.h,t.h).v,den=t.gain.length,root={root:t.root,oracle:opt,denominator:den,depths:{}};
 for(const d of [0,1,2,t.h].filter((x,j,a)=>a.indexOf(x)===j)){const c=certificate(t,d),r=verify(t,c);ck(r.lower<=opt&&opt<=r.upper,"bound violated");if(d===t.h)ck(r.upper===opt,"full upper");
 const k=d===t.h?"full":String(d),z=totals[k]??={n:0,gap:0,regret:0,records:0,scans:0,arcs:0};z.n++;z.gap+=r.gap/den;z.regret+=(opt-r.lower)/den;z.records+=r.states;z.scans+=r.scans;z.arcs+=r.arcs;root.depths[k]={gap:r.gap/den,regret:(opt-r.lower)/den,states:r.states,scans:r.scans};
 if(d===t.h&&i<16){
  const mutate=[x=>{x.upper--;},x=>{x.lower++;x.gap--;},x=>{x.gap++;},x=>{x.contract+="bad";},x=>{delete x.records[Object.keys(x.records)[0]];},x=>{x.actions["0:0:"+t.h]=t.n;},x=>{x.records["unused"]={kind:"cut",u:999};}];
  for(const f of mutate){const x=JSON.parse(JSON.stringify(c));f(x);let rejected=false;try{verify(t,x);}catch{rejected=true;}ck(rejected,"malformed proof accepted");negative++;}
 }
 }rows.push(root);}
 for(const v of Object.values(totals))for(const k of ["gap","regret","records","scans","arcs"])v["mean_"+k]=v[k]/v.n;
 return {n,negative_proofs_rejected:negative,totals,rows,scope:"exact finite proof checker; checker scans/arcs measured as counts, not CPU timings"};
}
function dot(a,b){return a.reduce((n,x,j)=>n+x*b[j],0);}
function idsSorted(a){return a.slice().sort();}
function sourceKey(x){return JSON.stringify([x.schema,x.world,x.epoch,idsSorted(x.ids)]);}
function vec(src,id){const r=prng("train",src.world,Number(id.slice(1))+src.epoch*1301);return Array.from({length:4},()=>r(41)-20);}
function scoreAll(src,w){let best=null;for(const id of src.ids){const score=dot(vec(src,id),w);if(!best||score>best.score||(score===best.score&&id<best.id))best={id,score};}return best;}
function compile(src,w){
 const vectors=Object.fromEntries(src.ids.map(id=>[id,vec(src,id)])),winner=scoreAll(src,w),v=vectors[winner.id],other=src.ids.filter(x=>x!==winner.id),minGap=Math.min(...other.map(id=>dot(v.map((x,k)=>x-vectors[id][k]),w))),radius=v.map((x,k)=>Math.max(...other.map(id=>Math.abs(x-vectors[id][k]))));
 return {key:sourceKey(src),winner:winner.id,source_weights:w.slice(),min_gap:minGap,radius,vectors};
}
function validGuard(c,src,w){if(c.key!==sourceKey(src)||!src.ids.includes(c.winner))return false;return c.min_gap>=dot(c.radius,w.map((x,i)=>Math.abs(x-c.source_weights[i])));}
function requests(split,i){
 const r=prng(split,i,224),n=[16,32,64][i%3],src={schema:"reward-vector-v1",world:(r(1000000)+({train:0,dev:1000000,test:2000000}[split])),epoch:1+r(5),ids:Array.from({length:n},(_,j)=>"a"+j)},w=Array.from({length:4},()=>1+r(9)),c=compile(src,w),rows=[];
 for(let j=0;j<12;j++){
  let target={...src,ids:src.ids.slice()},weights=w.slice(),type=["same","permutation","small_shift","large_shift","revoked","world_changed"][j%6];
  if(type==="permutation"){for(let k=target.ids.length-1;k>0;k--){const u=r(k+1);[target.ids[k],target.ids[u]]=[target.ids[u],target.ids[k]];}}
  if(type==="small_shift"){const k=r(4);weights[k]+=r(3)-1;}
  if(type==="large_shift")weights=weights.map(x=>x+r(15)-7);
  if(type==="revoked")target.ids=target.ids.filter(x=>x!==c.winner);
  if(type==="world_changed")target.epoch++;
  rows.push({root:"pg03/c/"+split+"/"+i+"/"+j,split,family:type,source:src,source_weights:w,certificate:{winner:c.winner,min_gap:c.min_gap,radius:c.radius},target,weights});
 }
 return {src,w,c,rows};
}
function memoryDecision(c,t,w){
 const match=c.key===sourceKey(t);
 if(validGuard(c,t,w))return {action:c.winner,mode:"certified",feature_evals:0,score_evals:0,guard_components:4,identity_items:t.ids.length};
 if(match){let b=null;for(const id of t.ids){const score=dot(c.vectors[id],w);if(!b||score>b.score||(score===b.score&&id<b.id))b={id,score};}return {action:b.id,mode:"cached_score",feature_evals:0,score_evals:t.ids.length,guard_components:4,identity_items:t.ids.length};}
 return {action:scoreAll(t,w).id,mode:"cold",feature_evals:t.ids.length,score_evals:t.ids.length,guard_components:0,identity_items:t.ids.length};
}
function memoryBench(n=96){
 const sums={requests:0,naive_index_wrong:0,naive_id_wrong:0,guard_wrong:0,cold_feature_evals:0,cold_score_evals:0,cached_feature_evals:0,cached_score_evals:0,guard_feature_evals:0,guard_score_evals:0,guard_components:0,identity_items:0,source_compile_feature_evals:0,source_compile_score_evals:0,source_certificate_comparisons:0,certified:0,cached_score:0,cold:0};const byType={};
 for(let i=0;i<n;i++){const {src,w,c,rows}=requests("test",i);const z=sums;z.source_compile_feature_evals+=2*src.ids.length;z.source_compile_score_evals+=src.ids.length;z.source_certificate_comparisons+=4*(src.ids.length-1);
  for(const row of rows){const t=row.target,v=row.weights,b=scoreAll(t,v),ix=t.ids[src.ids.indexOf(c.winner)],good=id=>t.ids.includes(id)&&dot(vec(t,id),v)===b.score,match=c.key===sourceKey(t),m=memoryDecision(c,t,v);
  z.requests++;z.naive_index_wrong+=Number(!good(ix));z.naive_id_wrong+=Number(!good(c.winner));z.guard_wrong+=Number(!good(m.action));ck(good(m.action),"bad guard");
  z.cold_feature_evals+=t.ids.length;z.cold_score_evals+=t.ids.length;z.cached_feature_evals+=match?0:t.ids.length;z.cached_score_evals+=t.ids.length;z.guard_feature_evals+=m.feature_evals;z.guard_score_evals+=m.score_evals;z.guard_components+=m.guard_components;z.identity_items+=m.identity_items;z[m.mode]++;
  const f=byType[row.family]??={n:0,naive_index_wrong:0,naive_id_wrong:0,certified:0};f.n++;f.naive_index_wrong+=Number(!good(ix));f.naive_id_wrong+=Number(!good(c.winner));f.certified+=Number(m.mode==="certified");}
 }return {n,sums,byType,scope:"exact source key binds world, epoch, schema and stable action IDs; cache feature/score/guard counts separate, sorting/hash/memory/runtime unpriced; source compile charged separately"};
}
function memoryTrace(split,i,j){
 const {c,rows}=requests(split,i),row=rows[j],m=memoryDecision(c,row.target,row.weights),b=scoreAll(row.target,row.weights);ck(dot(vec(row.target,m.action),row.weights)===b.score,"bad training label");
 const user={source:row.source,source_weights:row.source_weights,certificate:row.certificate,target:row.target,weights:row.weights};
 const messages=[{role:"system",content:"A source certificate binds the exact schema, world, epoch and set of action IDs. It stores source winner, minimum utility gap over challengers and maximum absolute per-feature contrasts. If the target identity matches, a certificate authorizes reuse when min_gap >= sum(radius[k]*abs(new_weight[k]-source_weight[k])). Action order is immaterial. Otherwise ask for exact cached scoring or cold retrieval. Return one JSON action."},{role:"user",content:JSON.stringify(user)}];
 const decision=m.mode==="certified"?{tool:"finish",action:m.action,certificate:"verified_margin"}:{tool:m.mode==="cold"?"refresh_and_score":"score_cached"};
 messages.push({role:"assistant",content:JSON.stringify(decision)});
 if(m.mode!=="certified"){messages.push({role:"tool",content:JSON.stringify({winner:b.id,score:b.score,verified:true})});messages.push({role:"assistant",content:JSON.stringify({tool:"finish",action:b.id,certificate:"exact_score"})});}
 return {root:row.root,split,family:"memory_"+row.family,format:"pg03-memory-v1",verified:true,messages};
}

export { certificate, verify, proofBench, memoryBench, memoryTrace, requests, memoryDecision };
