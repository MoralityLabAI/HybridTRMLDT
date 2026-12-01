
/* PG03-A: explicit intervention contracts. All values use integer numerators. */
const families=["observe","act","policy","identify","predictor_commit","predictor_override","potential_bounds","ordered_edits","dynamic_quotient"];
function assert(ok,msg="assertion"){if(!ok)throw Error(msg);}
function rng(split,i,tag=0){const k={train:1,dev:2,test:3}[split];assert(k&&Number.isSafeInteger(i)&&i>=0&&i<100000000,"root");let x=(Math.imul(i+1,2654435761)^Math.imul(k,1597334677)^Math.imul(tag+1,2246822519))>>>0||1;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n;};}
function best(values){const v=Math.max(...values);return values.map((x,i)=>x===v?i:-1).filter(i=>i>=0);}
function same(a,b){return JSON.stringify(a)===JSON.stringify(b);}
function partition(labels){const m=new Map();return labels.map(x=>{const k=JSON.stringify(x);if(!m.has(k))m.set(k,m.size);return m.get(k);});}
function contract(t,p){return p.every((a,i)=>p.every((b,j)=>a!==b||(t.contrast[i]===t.contrast[j]&&t.probes.every(g=>g[i].obs===g[j].obs&&p[g[i].next]===p[g[j].next]))));}
function quotient(t){let p=partition(t.contrast);for(;;){const q=partition(p.map((c,i)=>[c,...t.probes.flatMap(g=>[g[i].obs,p[g[i].next]])]));if(same(p,q))return p;p=q;}}
function partitions(n){const out=[];function walk(p,m){if(p.length===n){out.push(p);return;}for(let j=0;j<=m+1;j++)walk([...p,j],Math.max(m,j));}walk([0],0);return out;}
function task(split,i){
 const r=rng(split,i,13),family=families[i%families.length],root="pg03/a/"+split+"/"+i;
 if(["observe","act","policy","identify"].includes(family)){
  const benefit=2+r(28),cost=1+r(18),coupling=r(11);
  return {root,split,family,benefit,cost,...(family==="policy"?{coupling_tenths:coupling}:{})};
 }
 if(family.startsWith("predictor")){
  return {root,split,family,accuracy_tenths:5+r(6),large:3+r(35),small:1+r(6),...family==="predictor_override"?{commit:[r(2),r(2)],full:r(2)}:{}};
 }
 if(family==="potential_bounds"){
  const counts=[0,0,0,0];for(let j=0,n=4+r(4);j<n;j++)counts[r(4)]++;
  return {root,split,family,counts,monotone:r(2)===1};
 }
 if(family==="ordered_edits"){
  const n=3+r(4);return {root,split,family,start:r(n),f:Array.from({length:n},()=>r(n)),g:Array.from({length:n},()=>r(n)),utility:Array.from({length:n},()=>r(31)-15)};
 }
 const n=4+r(3),blocks=2+r(2),classOf=Array.from({length:n},(_,j)=>j%blocks),contrastBy=Array.from({length:blocks},()=>r(3));
 const kernels=Array.from({length:2},()=>Array.from({length:blocks},()=>({obs:r(2),dest:r(blocks)})));
 const probes=kernels.map(g=>classOf.map(c=>{const pool=classOf.map((x,j)=>x===g[c].dest?j:-1).filter(j=>j>=0);return {obs:g[c].obs,next:pool[r(pool.length)]};}));
 return {root,split,family,contrast:classOf.map(c=>contrastBy[c]),probes};
}
function values(t,scope=t.family){const B=t.benefit,C=t.cost;
 if(scope==="observe")return [0,20*(B-C)];
 if(scope==="act")return [10*B,10*B-20*C];
 if(scope==="policy"){const q=t.coupling_tenths;return [(10-q)*B,(10+q)*B-20*C];}
 throw Error("scope");}
function predictValues(t){return [[0,0],[0,1],[1,0],[1,1]].map(([e,f])=>{const p=f?t.accuracy_tenths:10-t.accuracy_tenths;return p*(t.large+t.small*(1-f))+(10-p)*t.small*(1-e);});}
function solve(t){
 if(["observe","act","policy"].includes(t.family)){const v=values(t);return {denominator:20,values:v,optimal:best(v)};}
 if(t.family==="identify"){const lo=-20*t.cost,hi=20*(t.benefit-t.cost);return {denominator:20,advantage_interval:[lo,hi],robust_action:hi<=0?0:lo>=0?1:null};}
 if(t.family==="predictor_commit"){const v=predictValues(t);return {denominator:10,values:v,optimal:best(v)};}
 if(t.family==="predictor_override"){const v=[t.full*t.large+t.small,t.full*t.large];return {denominator:1,values:v,optimal:best(v)};}
 if(t.family==="potential_bounds"){const [a,b,c,d]=t.counts;return {denominator:a+b+c+d,ate_numerators:[t.monotone?0:-(b+c),a+d]};}
 if(t.family==="ordered_edits"){const a=t.g[t.f[t.start]],b=t.f[t.g[t.start]],v=[t.utility[a],t.utility[b]];return {states:[a,b],values:v,optimal:best(v)};}
 return {partition:quotient(t)};
}
function audit(t,a){
 if(["observe","act","policy"].includes(t.family)){
  const out=[0,0];for(let act=0;act<2;act++)for(let u=0;u<2;u++)for(let z=0;z<10;z++){
   if(t.family==="observe"&&u!==act)continue;
   const response=t.family==="policy"&&z<t.coupling_tenths?act:u;
   out[act]+=(t.benefit*response-t.cost*act)*(t.family==="observe"?2:1);
  }assert(same(a.values,out)&&same(a.optimal,best(out)),"intervention audit");return 40;
 }
 if(t.family==="identify"){const diffs=[];for(let q=0;q<=10;q++){const v=values({...t,coupling_tenths:q},"policy");diffs.push(v[1]-v[0]);}assert(same(a.advantage_interval,[Math.min(...diffs),Math.max(...diffs)]),"identification");return 11;}
 if(t.family==="predictor_commit"){
  const v=[];for(let e=0;e<2;e++)for(let f=0;f<2;f++){let s=0;for(let u=0;u<10;u++){const full=u<(f?t.accuracy_tenths:10-t.accuracy_tenths);const act=full?f:e;s+=Number(full)*t.large+t.small*(1-act);}v.push(s);}
  assert(same(a.values,v)&&same(a.optimal,best(v)),"commit audit");return 40;
 }
 if(t.family==="predictor_override"){assert(a.values[0]-a.values[1]===t.small&&same(a.optimal,[0]),"override");return 2;}
 if(t.family==="potential_bounds"){
  const observed=t.counts.flatMap((n,j)=>Array.from({length:n},()=>j));let lo=Infinity,hi=-Infinity,checks=0;
  for(let m=0;m<1<<observed.length;m++){let v=0,ok=true;observed.forEach((j,i)=>{const z=j>>1,y=j&1,other=(m>>i)&1,y0=z?other:y,y1=z?y:other;if(t.monotone&&y1<y0)ok=false;v+=y1-y0;});if(ok){lo=Math.min(lo,v);hi=Math.max(hi,v);checks++;}}
  assert(same(a.ate_numerators,[lo,hi]),"bounds");return checks;
 }
 if(t.family==="ordered_edits"){assert(a.states[0]===t.g[t.f[t.start]]&&a.states[1]===t.f[t.g[t.start]]&&same(a.optimal,best(a.values)),"ordered");return 2;}
 const pp=partitions(t.contrast.length).filter(p=>contract(t,p));assert(contract(t,a.partition),"unstable partition");for(const p of pp)for(let i=0;i<p.length;i++)for(let j=0;j<p.length;j++)if(p[i]===p[j])assert(a.partition[i]===a.partition[j],"not coarsest");return partitions(t.contrast.length).length;
}
const instructions={
observe:"U is uniform binary. Natural action A=U, policy output Z=U, partner response R=U. Use E[B R-C A | A=a] for a=0,1. Report both utility numerators over 20 and all optimal action indices.",
act:"U is uniform binary. Override the physical act A=a, holding natural policy output Z=U; partner R=U. Use E[B R-C A | do(A=a)]. Report both utility numerators over 20 and all optimal action indices.",
policy:"U is uniform binary. Commit policy output Z=a and set A=a. Independently with probability coupling_tenths/10 partner R=Z, otherwise R=U. Report expected B R-C A utility numerators over 20 and all optimal action indices.",
identify:"Natural records have A=Z=R=U; physical overrides change A alone. All these observations are identical for coupling q in [0,1], with R=Z with probability q and R=U otherwise under policy commitment Z=A=a. Report sharp interval of policy action 1 minus 0 expected utility, numerator over 20, and a weakly optimal action across the interval (null when neither is robust).",
predictor_commit:"Policy maps empty/full observations to 0=two boxes or 1=one box. The predictor fills the large box with probability accuracy_tenths/10 when full-branch action is 1, otherwise 1-accuracy_tenths/10. Committing and following the policy, utility is full*large + small*(1-action). Evaluate policies 00,01,10,11 in that order, numerators over 10, and all maximizing policy indices.",
predictor_override:"Policy has already been committed and box full/empty observed. Physical action override changes the small-box take only. Evaluate immediate utility for 0=two boxes, 1=one box (denominator 1), and optimal indices. This is the override subgame.",
potential_bounds:"Observed counts ordered (Z,Y)=(0,0),(0,1),(1,0),(1,1); binary potential outcomes, consistency, no exchangeability. If monotone is true impose Y1>=Y0. Give sharp average treatment effect numerator interval over total population.",
ordered_edits:"Apply f then g, or g then f, from start. Report terminal state indices, utility values and all optimal ordering indices in that order.",
dynamic_quotient:"Find coarsest stable partition preserving terminal contrast, probe observation and next-state class for each deterministic probe. Return canonical restricted-growth partition in state order, beginning at class 0."
};
function packet(t,a){return {root:t.root,split:t.split,family:t.family,format:"pg03-intervention-v1",verified:true,messages:[{role:"system",content:"Evaluate only the stated finite intervention contract. Return JSON with the requested fields, including ties. Do not infer unobserved coupling from natural behavior."},{role:"user",content:instructions[t.family]+"\n"+JSON.stringify(Object.fromEntries(Object.entries(t).filter(([k])=>!["root","split","family"].includes(k))))},{role:"assistant",content:JSON.stringify(a)}]};}
function bench(n=576){const counts={},rootRows=[];let checks=0;for(let i=0;i<n;i++){const t=task("test",i),a=solve(t);checks+=audit(t,a);const b=counts[t.family]??={n:0,verified:0,scope_only:{observe:{ok:0,regret:0},act:{ok:0,regret:0},policy:{ok:0,regret:0}}};b.n++;b.verified++;
 if(["observe","act","policy"].includes(t.family)){
  for(const s of ["observe","act","policy"]){const v=values({...t,coupling_tenths:t.coupling_tenths??5},s),choice=best(v)[0],reg=Math.max(...a.values)-a.values[choice];b.scope_only[s].ok+=Number(reg===0);b.scope_only[s].regret+=reg/20;}
 }
 rootRows.push({root:t.root,family:t.family,verified:true});
 }return {n,checks,counts,rootRows,scope:"finite explicit contracts; fixed-scope baselines choose first maximizing action, policy baseline uses q=0.5 if unspecified"};}

export { families, rng, assert, same, task, solve, audit, packet, bench };
