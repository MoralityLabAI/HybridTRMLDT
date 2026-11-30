import { task, solve, audit, packet } from "./interventions.mjs";
import { make, teacherTrace } from "./planner.mjs";
import { certificate, verify, memoryTrace } from "./certified_memory.mjs";
import { versionTrace } from "./version_space.mjs";

/* PG03 train-only text and chat packet generation. No held-out data is exported. */
function ensure(x,msg="invalid example"){if(!x)throw Error(msg);}
function proofTrace(i,negative){
 const t=make("train",i+30000),d=Math.min(t.h,i%3),c=certificate(t,d);
 let verdict;const ref=JSON.parse(JSON.stringify(c));
 if(negative){switch(i%4){case 0:ref.lower++;ref.gap--;break;case 1:ref.contract+="invalid";break;case 2:delete ref.records["0:0:"+t.h];break;case 3:ref.actions["0:0:"+t.h]=t.n;break;}}
 try{const z=verify(t,ref);verdict={accepted:true,lower_numerator:z.lower,upper_numerator:z.upper,gap_numerator:z.gap,denominator:t.gain.length};}
 catch{verdict={accepted:false};}
 ensure(verdict.accepted===!negative,"proof label");
 const system="Check a finite planning certificate for a uniform latent binary assignment, with terminal utility 0 for decline or gain[s] for take. A query j costs cost[j], reveals bit j and reduces remaining horizon. Records keyed mask:bits:h hold upper numerators. Expanded nodes must cover stop and every legal query's sum of child upper numerators minus parent mass times cost. A cut must bound max(stop, positive gain sum minus parent mass times minimum remaining query cost). Check the exact contract [n,h,cost,gain], replay the proposed policy on every completion to verify the lower numerator, require reachable records only and verify the root gap. Return JSON accepted, and when valid lower_numerator, upper_numerator, gap_numerator and denominator.";
 return {root:"pg03/proof/train/"+i+"/"+Number(negative),split:"train",family:negative?"proof_invalid":"proof_valid",format:"pg03-proof-v1",verified:true,messages:[{role:"system",content:system},{role:"user",content:JSON.stringify({n:t.n,h:t.h,cost:t.cost,gain:t.gain,certificate:ref})},{role:"assistant",content:JSON.stringify(verdict)}]};
}
function groupOf(r){return r.root.startsWith("pg03/c/")||r.root.startsWith("pg03/proof/")?r.root.split("/").slice(0,-1).join("/"):r.root;}
function packed(r){
 ensure(r.split==="train"&&r.verified===true,"training custody");let text="",assistant_spans=[];
 for(const m of r.messages){text+="### "+m.role+"\n";const start=text.length;text+=m.content;const end=text.length;if(m.role==="assistant")assistant_spans.push([start,end]);text+="\n";}
 ensure(assistant_spans.length>0,"empty assistant");
 return {root:r.root,group:groupOf(r),split:r.split,family:r.family,format:r.format,verified:true,text,assistant_spans};
}
function* examples(){
 for(let i=0;i<1152;i++){const t=task("train",i),a=solve(t);audit(t,a);yield packet(t,a);}
 for(let i=0;i<1536;i++)yield teacherTrace(make("train",i));
 for(let i=0;i<128;i++)for(let j=0;j<12;j++)yield memoryTrace("train",i,j);
 for(let i=0;i<384;i++)for(const p of ["member","outside"])yield versionTrace("train",i,p);
 for(let i=0;i<192;i++)for(const bad of [false,true])yield proofTrace(i,bad);
}

export { proofTrace, packed, examples };
