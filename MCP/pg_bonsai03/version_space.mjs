import { prng, check } from "./planner.mjs";

/* PG03-D: bounded transition-table verification with explicit family membership. */
function eq(a,b){return JSON.stringify(a)===JSON.stringify(b);}
function versionWorld(split,i,panel){
 const r=prng(split,i,panel==="member"?431:941),states=4+r(3),cells=states*2,base=Array.from({length:cells},()=>r(cells)),actual=base.slice(),edits=panel==="member"?r(2):2+r(2),changed=[];
 for(let k=0;k<edits;k++){let j;do{j=r(cells);}while(changed.includes(j));changed.push(j);actual[j]=(base[j]+1+r(cells-1))%cells;}
 const targets=[];while(targets.length<Math.min(cells,4+r(2))){let j=r(cells);if(!targets.includes(j))targets.push(j);}
 return {root:"pg03/d/"+split+"/"+panel+"/"+i,split,panel,states,base,actual,targets:targets.sort((a,b)=>a-b),membership_verified:panel==="member"&&i%2===0};
}
function enumerateFamily(w){const a=[w.base.slice()];for(let j=0;j<w.base.length;j++)for(let z=0;z<w.base.length;z++)if(z!==w.base[j]){const t=w.base.slice();t[j]=z;a.push(t);}return a;}
function versionState(w){return {w,V:enumerateFamily(w),checked:new Map(),queries:0};}
function read(st,j){check(Number.isInteger(j)&&j>=0&&j<st.w.base.length&&!st.checked.has(j),"invalid read");const z=st.w.actual[j];st.checked.set(j,z);st.queries++;st.V=st.V.filter(t=>t[j]===z);return z;}
function valueAt(st,j,mode){
 if(st.checked.has(j))return {value:st.checked.get(j),proof:"direct"};
 if(mode==="naive")return {value:st.w.base[j],proof:"unverified"};
 if(mode==="conditional"||(mode==="guarded"&&st.w.membership_verified)||(mode==="challenge"&&st.w.membership_verified)){
  if(st.V.length&&st.V.every(t=>t[j]===st.V[0][j]))return {value:st.V[0][j],proof:"membership_conditional"};
 }return null;
}
function unresolved(st,mode){return st.w.targets.filter(j=>valueAt(st,j,mode)===null);}
function choose(st,mode){
 const u=unresolved(st,mode),todo=Array.from({length:st.w.base.length},(_,j)=>j).filter(j=>!st.checked.has(j));if(!u.length)return null;
 if(mode==="challenge"&&st.queries===0){const non=todo.filter(j=>!st.w.targets.includes(j));if(non.length)return non[0];}
 if(mode==="direct"||mode==="guarded"&&!st.w.membership_verified||mode==="challenge"&&!st.w.membership_verified||!st.V.length)return u[0];
 // Greedy split, weighted towards required target cells. Host reads true cells.
 function score(j){const counts=new Map();for(const t of st.V)counts.set(t[j],(counts.get(t[j])||0)+1);let sq=0;for(const x of counts.values())sq+=x*x;return 1-sq/(st.V.length*st.V.length)+(u.includes(j)?1:0);}
 return todo.sort((a,b)=>score(b)-score(a)||a-b)[0];
}
function play(w,mode,budget){
 const st=versionState(w);if(mode!=="naive")while(st.queries<budget){const j=choose(st,mode);if(j===null)break;read(st,j);}
 const outputs=w.targets.map(j=>({cell:j,...(valueAt(st,j,mode)||{value:null,proof:"abstain"})}));
 const falseOut=outputs.filter(x=>x.value!==null&&x.value!==w.actual[x.cell]).length,answered=outputs.filter(x=>x.value!==null).length;
 if(mode==="guarded"||mode==="challenge"||mode==="direct")check(falseOut===0,"strict guard violated");
 return {queries:st.queries,answered,falseOut,accepted:Number(falseOut===0&&answered===w.targets.length),allTargets:w.targets.length,contradiction:Number(!st.V.length),conditional:outputs.filter(x=>x.proof==="membership_conditional").length,outputs};
}
function versionBench(n=192){
 const rows=[],summary={};for(const panel of ["member","outside"])for(let i=0;i<n;i++){
  const w=versionWorld("test",i,panel),family=enumerateFamily(w),member=family.some(t=>eq(t,w.actual));check(member===(panel==="member"),"family generation");
  const r={root:w.root,membership_verified:w.membership_verified,targets:w.targets.length,arms:{}};
  for(const mode of ["naive","direct","conditional","guarded","challenge"])for(const budget of [2,4,6]){
   const p=play(w,mode,budget),key=panel+"|"+mode+"|"+budget,z=summary[key]??={panel,mode,budget,roots:0,accepted:0,queries:0,answered:0,targets:0,false_outputs:0,conditional_outputs:0,contradictions:0};
   z.roots++;z.accepted+=p.accepted;z.queries+=p.queries;z.answered+=p.answered;z.targets+=p.allTargets;z.false_outputs+=p.falseOut;z.conditional_outputs+=p.conditional;z.contradictions+=p.contradiction;r.arms[mode+"|"+budget]={accepted:p.accepted,queries:p.queries,answered:p.answered,false:p.falseOut};
  }rows.push(r);
 }
 for(const z of Object.values(summary)){z.queries_per_accept=z.accepted?z.queries/z.accepted:null;z.coverage=z.answered/z.targets;z.false_rate=z.answered?z.false_outputs/z.answered:null;}
 return {roots:2*n,summary,rows,scope:"member guarantee supplied for half the in-family roots. The conditional arm treats all roots as members and may issue wrong outputs outside its stated contract. Direct and strict guarded paths independently check untrusted cells."};
}
function versionTrace(split,i,panel){
 const w=versionWorld(split,i,panel),st=versionState(w),mode="guarded",messages=[{role:"system",content:"You are checking candidate finite-state transition tables. Each cell encodes a next-state/output pair as 2*next_state+output. A proposed family contains the base table and every table with one changed cell. When family membership is host-verified, surviving candidates can certify unanimous cells. Otherwise only direct cell reads certify values. Read requested cells with {tool:read_cell,cell:j}; finish with {tool:finish,outputs:[{cell,value,proof}]} where proof is direct, membership_conditional or abstain. A missing value must be null. Respect the query budget."},{role:"user",content:JSON.stringify({base:w.base,states:w.states,targets:w.targets,membership_verified:w.membership_verified,budget:6})}];
 while(st.queries<6){const j=choose(st,mode);if(j===null)break;messages.push({role:"assistant",content:JSON.stringify({tool:"read_cell",cell:j})});const value=read(st,j);messages.push({role:"tool",content:JSON.stringify({cell:j,value,verified:true})});}
 const outputs=w.targets.map(j=>({cell:j,...(valueAt(st,j,mode)||{value:null,proof:"abstain"})}));check(outputs.every(x=>x.value===null||x.value===w.actual[x.cell]),"unsafe label");messages.push({role:"assistant",content:JSON.stringify({tool:"finish",outputs})});
 return {root:w.root,split,family:"version_space_"+panel,format:"pg03-version-v1",verified:true,messages};
}

export { versionWorld, enumerateFamily, versionState, read, valueAt, choose, play, versionBench, versionTrace };
