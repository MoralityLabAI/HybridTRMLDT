/* A line-oriented environment bridge; the model never receives hidden records. */
import readline from "node:readline";
import { makeWorld, newState, act, publicOptions, feat, certificate, label, teacher, rankLabel, bytes } from "./core.mjs";
let state=null,opts=[];
function obs(){opts=publicOptions(state);return {done:state.done,features:opts.map(x=>feat(state,x)),actions:opts,certifiable:opts.map(x=>x.tool==="read_evidence"&&Boolean(certificate(state.w.task,state.issued[x.ref]))),teacher:teacher(state,opts),valid:opts.map(x=>rankLabel(state,x)===0)};}
function view(mode){if(state.done)return {done:true,accepted:state.accepted,calls:state.calls,observation_bytes:state.obs_bytes};const o=obs();if(mode!=="oracle"){delete o.teacher;delete o.valid;}return o;}
for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){
 try{const q=JSON.parse(line);let out;
 if(q.op==="reset"){state=newState(makeWorld(q.split,q.index));out=view(q.mode);}
 else if(q.op==="step"){if(!state||state.done||!Number.isInteger(q.index)||!opts[q.index])throw Error("invalid action index");act(state,opts[q.index]);out=view(q.mode);}
 else throw Error("unknown operation");
 console.log(JSON.stringify(out));}catch(e){console.log(JSON.stringify({error:String(e)}));}
}
