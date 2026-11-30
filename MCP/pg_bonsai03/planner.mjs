
/* PG03-B. Exact finite information acquisition. Uniform binary latent worlds. */
const PF=["parity","gated_parity","conjunction","majority","weighted","mux"];
function check(x,m="assertion"){if(!x)throw Error(m);}
function prng(split,i,tag=0){let x=(Math.imul(i+1,2654435761)^Math.imul({train:11,dev:22,test:33}[split],1597334677)^Math.imul(tag+1,2246822519))>>>0||1;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n;};}
function pop(x){let n=0;while(x){x&=x-1;n++;}return n;}
function bit(x,i){return (x>>i)&1;}
function make(split,i){
 check(["train","dev","test"].includes(split)&&Number.isSafeInteger(i)&&i>=0&&i<100000000,"root");
 const r=prng(split,i,31),family=PF[i%PF.length],n=split==="train"?3+r(3):split==="dev"?4+r(3):6+r(2),h=Math.max(1,n-r(3)),cost=Array.from({length:n},()=>1+r(4)),amp=8+r(45),offset=r(11)-5,weights=Array.from({length:n},()=>1+r(4)),th=Math.ceil(weights.reduce((s,x)=>s+x,0)/2);
 const gain=Array.from({length:1<<n},(_,s)=>{let b;
  if(family==="parity")b=pop(s)%2;
  else if(family==="gated_parity")b=bit(s,0)?pop(s>>1)%2:0;
  else if(family==="conjunction")b=Number(pop(s)===n);
  else if(family==="majority")b=Number(pop(s)>n/2);
  else if(family==="weighted")b=Number(weights.reduce((a,w,j)=>a+w*bit(s,j),0)>=th);
  else b=bit(s,0)?bit(s,1):bit(s,n-1);
  return (b?amp:-amp)+offset;
 });
 return {root:"pg03/b/"+split+"/"+i,split,family,n,h,cost,gain};
}
function choices(t,mask,h){return h>0?Array.from({length:t.n},(_,j)=>j).filter(j=>!(mask&(1<<j))):[];}
function planner(t,arm="oracle"){
 const memo=new Map(),statsCache=new Map();let work={state_evals:0,gain_scans:0,action_evals:0};
 function stats(m,b){const k=m+":"+b;if(statsCache.has(k))return statsCache.get(k);let mass=0,sum=0,pos=0;for(let s=0;s<t.gain.length;s++){work.gain_scans++;if((s&m)===b){mass++;sum+=t.gain[s];pos+=Math.max(0,t.gain[s]);}}const out={mass,sum,pos};statsCache.set(k,out);return out;}
 function stop(m,b){const z=stats(m,b);return {v:Math.max(0,z.sum),a:z.sum>0?"take":"decline"};}
 function value(m,b,h,d,macro=false){
  const k=[m,b,h,d,macro].join(":");if(memo.has(k))return memo.get(k);work.state_evals++;
  const z=stats(m,b),q=choices(t,m,h);let o=stop(m,b);
  if(macro&&q.length&&q.length<=h){
   const v=z.pos-z.mass*q.reduce((s,j)=>s+t.cost[j],0);
   const j=q.slice().sort((a,b)=>t.cost[a]-t.cost[b]||a-b)[0];
   work.action_evals++;if(v>o.v)o={v,a:j,macro:true};
  }
  if(d>0)for(const j of q){work.action_evals++;const m1=m|(1<<j),v=value(m1,b,h-1,d-1,macro).v+value(m1,b|(1<<j),h-1,d-1,macro).v-z.mass*t.cost[j];if(v>o.v)o={v,a:j};}
  memo.set(k,o);return o;
 }
 function pick(m,b,h){
  const q=choices(t,m,h),z=stop(m,b);
  if(arm==="stop")return z.a;
  if(arm==="fixed")return q.length?q.slice().sort((a,b)=>t.cost[a]-t.cost[b]||a-b)[0]:z.a;
  if(arm==="greedy")return value(m,b,h,1).a;
  if(arm==="two_step")return value(m,b,h,2).a;
  if(arm==="macro")return value(m,b,h,0,true).a;
  if(arm==="two_macro")return value(m,b,h,2,true).a;
  return value(m,b,h,h).a;
 }
 return {pick,value,stats,work};
}
function runPolicy(t,p){
 let net=0,gross=0,cost=0,probes=0,invalid=0;
 for(let s=0;s<t.gain.length;s++){let m=0,b=0,h=t.h,c=0,q=0;
  for(;;){const a=p.pick(m,b,h);if(typeof a==="string"){check(["take","decline"].includes(a),"invalid stop");const g=a==="take"?t.gain[s]:0;gross+=g;net+=g-c;cost+=c;probes+=q;break;}
   if(!Number.isInteger(a)||a<0||a>=t.n||!h||(m&(1<<a))){invalid++;throw Error("illegal query");}
   m|=1<<a;b|=s&(1<<a);h--;q++;c+=t.cost[a];
  }
 }
 return {net,gross,cost,probes,invalid,denominator:t.gain.length};
}
function tinyIndependent(t){
 function enumerate(states,remaining,h){
  const s=states.reduce((a,x)=>a+t.gain[x],0);let values=[0,s];
  if(h)for(const j of remaining){
   const r=remaining.filter(x=>x!==j),a=states.filter(x=>bit(x,j)===0),b=states.filter(x=>bit(x,j)===1);
   for(const va of enumerate(a,r,h-1))for(const vb of enumerate(b,r,h-1))values.push(va+vb-states.length*t.cost[j]);
  }return [...new Set(values)];
 }
 return Math.max(...enumerate(t.gain.map((_,i)=>i),Array.from({length:t.n},(_,i)=>i),t.h));
}
function publicTask(t){const {n,h,cost,gain}=t;return {n,h,cost,gain};}
function teacherTrace(t){
 const p=planner(t),r=prng(t.split,Number(t.root.split("/").at(-1)),99),world=r(1<<t.n);
 const system="The latent assignment is uniform over the n-bit cube. gain[s] is the payoff of take at assignment s; decline pays 0. probe(j) reveals bit j, costs cost[j], and consumes one of h probes. Maximize expected net utility. Use observed bits only. Return a JSON action {tool:probe,j:integer} or {tool:finish,action:take_or_decline}. Costs are sunk after probing. The tool response gives a verified observation.";
 const messages=[{role:"system",content:system},{role:"user",content:JSON.stringify(publicTask(t))}],decisions=[];let m=0,b=0,h=t.h,c=0;
 for(;;){
  const z=p.stats(m,b),q=choices(t,m,h),v=[0,z.sum,...q.map(j=>p.value(m|(1<<j),b,h-1,h-1).v+p.value(m|(1<<j),b|(1<<j),h-1,h-1).v-z.mass*t.cost[j])];
  const actions=[{tool:"finish",action:"decline"},{tool:"finish",action:"take"},...q.map(j=>({tool:"probe",j}))],a=p.pick(m,b,h),j=typeof a==="number"?q.indexOf(a)+2:a==="take"?1:0;
  check(v[j]===Math.max(...v),"teacher target");decisions.push({mask:m,bits:b,h,actions,action_value_numerators:v,denominator:z.mass,optimal:actions.map((_,i)=>v[i]===v[j]?i:-1).filter(i=>i>=0)});
  messages.push({role:"assistant",content:JSON.stringify(actions[j])});
  if(typeof a==="string")return {root:t.root,split:t.split,family:t.family,format:"pg03-probe-v1",verified:true,messages,decisions,realized_net:(a==="take"?t.gain[world]:0)-c,root_optimal_value_numerator:p.value(0,0,t.h,t.h).v,denominator:t.gain.length};
  const o=bit(world,a);m|=1<<a;b|=o<<a;h--;c+=t.cost[a];messages.push({role:"tool",content:JSON.stringify({j:a,bit:o,cost:t.cost[a],remaining:h})});
 }
}
function benchmark(n=384){
 const arms=["stop","fixed","greedy","two_step","macro","two_macro","oracle"],aggregate=Object.fromEntries(arms.map(a=>[a,{roots:0,net:0,regret:0,cost:0,probes:0,optimal:0,gain_scans:0,action_evals:0,state_evals:0}]));
 const byFamily={},rows=[];let tiny=0,completions=0;
 for(let i=0;i<32;i++){const r=prng("dev",i,712),t={n:2+r(2),h:2,cost:[1+r(3),1+r(3),1+r(3)],gain:[]};t.h=Math.min(t.h,t.n);t.gain=Array.from({length:1<<t.n},()=>r(19)-9);check(planner(t).value(0,0,t.h,t.h).v===tinyIndependent(t),"independent tree");tiny++;}
 for(let i=0;i<n;i++){
  const t=make("test",i),oracle=planner(t),ov=oracle.value(0,0,t.h,t.h).v,root={root:t.root,family:t.family,denominator:t.gain.length,oracle:ov,arms:{}};
  for(const a of arms){const p=a==="oracle"?oracle:planner(t,a),r=runPolicy(t,p),z=aggregate[a],den=r.denominator;check(r.net<=ov,"oracle dominance");if(a==="oracle")check(r.net===ov,"rollout equivalence");
   const reg=(ov-r.net)/den,rec={net:r.net/den,regret:reg,cost:r.cost/den,probes:r.probes/den,optimal:Number(reg===0),...p.work};root.arms[a]=rec;z.roots++;for(const k of Object.keys(rec))z[k]+=rec[k];completions+=den;
   const f=byFamily[t.family]??={};const q=f[a]??={n:0,regret:0,optimal:0};q.n++;q.regret+=reg;q.optimal+=rec.optimal;
  }rows.push(root);
 }
 for(const z of Object.values(aggregate))for(const k of ["net","regret","cost","probes","gain_scans","action_evals","state_evals"])z["mean_"+k]=z[k]/z.roots;
 return {n,tiny_independent_checks:tiny,completion_policy_rollouts:completions,aggregate,byFamily,rows,accounting:"declared probe costs included in utility; planning work counters include gain scans and candidate evaluation; runtime/physical compute unpriced"};
}

export { PF, check, prng, make, choices, planner, runPolicy, teacherTrace, benchmark };
