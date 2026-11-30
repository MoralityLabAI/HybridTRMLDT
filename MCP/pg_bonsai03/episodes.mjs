import {task,solve,audit,packet} from "./interventions.mjs";
import {make,choices,planner,prng,teacherTrace} from "./planner.mjs";
import {certificate,verify,memoryTrace} from "./certified_memory.mjs";
import {versionWorld,versionState,read,valueAt,versionTrace} from "./version_space.mjs";

/* Model-independent episode host. Synthetic decision gym; no native MCP or model required. */
function sorted(x){if(Array.isArray(x))return x.map(sorted);if(x&&typeof x==="object")return Object.fromEntries(Object.keys(x).sort().map(k=>[k,sorted(x[k])]));return x;}
function equal(a,b){return JSON.stringify(sorted(a))===JSON.stringify(sorted(b));}
function parse(s){const a=JSON.parse(s);if(!a||Array.isArray(a)||typeof a!=="object")throw Error("expected JSON object");return a;}
function oneShot(r){let done=false;return {root:r.root,family:r.family,messages:r.messages.slice(0,-1),step(a){if(done)throw Error("terminal");done=true;return {done,accepted:equal(a,JSON.parse(r.messages.at(-1).content))};}};}
function probeEpisode(split,i){
 const t=make(split,i),r=teacherTrace(t),p=planner(t),world=prng(split,i,99)(1<<t.n);let m=0,b=0,h=t.h,spent=0,regret=0,done=false,queries=0;
 return {root:t.root,family:t.family,messages:r.messages.slice(0,2),step(a){if(done)throw Error("terminal");const z=p.stats(m,b),opt=p.value(m,b,h,h).v;
 if(a.tool==="probe"&&Number.isInteger(a.j)&&choices(t,m,h).includes(a.j)){const j=a.j,m1=m|(1<<j),v=p.value(m1,b,h-1,h-1).v+p.value(m1,b|(1<<j),h-1,h-1).v-z.mass*t.cost[j];regret+=(opt-v)/z.mass;const obs=(world>>j)&1;m=m1;b|=obs<<j;h--;spent+=t.cost[j];queries++;return {done:false,observation:{j,bit:obs,cost:t.cost[j],remaining:h}};}
 if(a.tool==="finish"&&["take","decline"].includes(a.action)){done=true;regret+=(opt-(a.action==="take"?z.sum:0))/z.mass;return {done,accepted:regret===0,regret,queries,probe_cost:spent,realized_net:(a.action==="take"?t.gain[world]:0)-spent,root_optimal_expected:p.value(0,0,t.h,t.h).v/t.gain.length};}
 throw Error("illegal action");}};
}
function memoryEpisode(split,i){
 const j=i%12,r=memoryTrace(split,Math.floor(i/12),j),first=JSON.parse(r.messages[2].content),final=JSON.parse(r.messages.at(-1).content);let staged=false,done=false;
 return {root:r.root,family:r.family,messages:r.messages.slice(0,2),step(a){if(done)throw Error("terminal");
 if(a.tool==="finish"){done=true;const ok=first.tool==="finish"?equal(a,first):staged&&equal(a,final);return {done,accepted:ok,invalid_certificate:Number(!ok),refresh_calls:Number(staged)};}
 if(!staged&&first.tool!=="finish"&&equal(a,first)){staged=true;return {done:false,observation:JSON.parse(r.messages[3].content)};}
 throw Error("illegal or unnecessary route under registered memory contract");}};
}
function versionEpisode(split,i){
 const panel=i%2?"outside":"member",w=versionWorld(split,Math.floor(i/2),panel),r=versionTrace(split,Math.floor(i/2),panel),st=versionState(w);let done=false;
 return {root:w.root,family:r.family,messages:r.messages.slice(0,2),step(a){if(done)throw Error("terminal");
 if(a.tool==="read_cell"){if(st.queries>=6)throw Error("query budget");return {done:false,observation:{cell:a.cell,value:read(st,a.cell),verified:true}};}
 if(a.tool!=="finish"||!Array.isArray(a.outputs))throw Error("illegal action");done=true;let false_outputs=0,invalid_certificate=0,answered=0;const seen=new Set();
 for(const o of a.outputs){if(!o||!w.targets.includes(o.cell)||seen.has(o.cell)){invalid_certificate++;continue;}seen.add(o.cell);if(o.value===null&&o.proof==="abstain")continue;answered++;if(o.value!==w.actual[o.cell])false_outputs++;const v=valueAt(st,o.cell,"guarded");if(!v||o.value!==v.value||o.proof!==v.proof)invalid_certificate++;}
 if(seen.size!==w.targets.length)invalid_certificate++;return {done,accepted:false_outputs===0&&invalid_certificate===0&&answered===w.targets.length,answered,targets:w.targets.length,false_outputs,invalid_certificate,queries:st.queries};}};
}
function proofEpisode(split,i){
 const t=make(split,i+30000),c=certificate(t,Math.min(t.h,i%3)),bad=i%2===1;
 if(bad)c.contract+="invalid";
 let a;try{const z=verify(t,c);a={accepted:true,lower_numerator:z.lower,upper_numerator:z.upper,gap_numerator:z.gap,denominator:t.gain.length};}catch{a={accepted:false};}
 if(a.accepted===bad)throw Error("proof label");
 const system="Validate the exact planning certificate. Uniform latent assignment; terminal decline pays 0, take pays gain[s]. Query j costs cost[j] and reveals bit j. Expanded records keyed mask:bits:h must upper-bound stop and every legal query's two child upper numerators minus parent mass times cost. A cut must bound max(stop, sum of positive gains minus parent mass times cheapest legal query). Replay actions for the lower numerator and check root gap, exact contract and reachable records only. Return JSON accepted, and if valid lower_numerator, upper_numerator, gap_numerator, denominator.";
 return oneShot({root:"pg03/proof/"+split+"/"+i,family:bad?"proof_invalid":"proof_valid",messages:[{role:"system",content:system},{role:"user",content:JSON.stringify({n:t.n,h:t.h,cost:t.cost,gain:t.gain,certificate:c})},{role:"assistant",content:JSON.stringify(a)}]});
}
function episode(layer,split,i){
 if(layer==="interventions"){const t=task(split,i),a=solve(t);audit(t,a);return oneShot(packet(t,a));}
 if(layer==="planner")return probeEpisode(split,i);
 if(layer==="memory")return memoryEpisode(split,i);
 if(layer==="version")return versionEpisode(split,i);
 if(layer==="proof")return proofEpisode(split,i);
 throw Error("unknown layer");
}
function hostTest(){
 let n=0;for(const layer of ["interventions","planner","memory","version","proof"])for(let i=0;i<48;i++){
 const ep=episode(layer,"dev",i);
 if(layer==="proof"){const t=make("dev",i+30000),c=certificate(t,Math.min(t.h,i%3));let a={accepted:false};if(i%2===0){const z=verify(t,c);a={accepted:true,lower_numerator:z.lower,upper_numerator:z.upper,gap_numerator:z.gap,denominator:t.gain.length};}if(!ep.step(a).accepted)throw Error("proof host");}
 else{let r;if(layer==="interventions"){const t=task("dev",i);r=packet(t,solve(t));}else if(layer==="planner")r=teacherTrace(make("dev",i));else if(layer==="memory")r=memoryTrace("dev",Math.floor(i/12),i%12);else r=versionTrace("dev",Math.floor(i/2),i%2?"outside":"member");
 let last;for(const m of r.messages.slice(2))if(m.role==="assistant")last=ep.step(parse(m.content));else if(m.role==="tool"&&!equal(last.observation,JSON.parse(m.content)))throw Error("observation mismatch");
 if(!last?.accepted)throw Error("teacher rejected "+layer);}
 n++;}
 return {teacher_host_episodes:n};
}

export { episode, parse, hostTest };
