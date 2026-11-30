/* Run a locally served Bonsai checkpoint against the verified synthetic MCP fixture.
   Requires Node 20+; no external service, credentials or network fallback. */
import fs from "node:fs";
import path from "node:path";
import { makeWorld,newState,act,userTask,systemText,render,bytes,invariant } from "./core.mjs";
function arg(k,f){const i=process.argv.indexOf("--"+k);return i<0?f:process.argv[i+1];}
const endpoint=new URL(arg("base-url","http://127.0.0.1:8080/v1/"));invariant(endpoint.protocol==="http:"&&["127.0.0.1","localhost","[::1]"].includes(endpoint.hostname),"loopback only");invariant(!endpoint.username&&!endpoint.password,"no credentials");if(!endpoint.pathname.endsWith("/"))endpoint.pathname+="/";
const model=arg("model",""),split=arg("split","dev"),n=Number(arg("n",32)),first=Number(arg("first",0)),out=arg("out","runs/pg02/rollouts"),maxTurns=Number(arg("max-turns",16)),maxTokens=Number(arg("max-tokens",256)),contextLimit=Number(arg("context-limit",8192)),timeout=Number(arg("timeout-ms",120000));
invariant(model&&["train","dev","test"].includes(split)&&n>0&&n<=4096&&maxTurns>0&&maxTurns<=32&&maxTokens>0&&contextLimit>maxTokens,"invalid arguments");
invariant(split!=="test"||process.argv.includes("--locked-test"),"test requires explicit flag");
const origin=endpoint.origin,diagnostic=process.argv.includes("--allow-unqualified-tokenizer");
async function req(url,body){const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body),redirect:"error",signal:AbortSignal.timeout(timeout)});if(!r.ok)throw Error("HTTP "+r.status+" "+(await r.text()).slice(0,160));return r.json();}
async function preflight(messages){
 try{const t=await req(origin+"/apply-template",{messages});const prompt=typeof t.prompt==="string"?t.prompt:typeof t.content==="string"?t.content:null;invariant(prompt!==null,"template endpoint omitted rendered prompt");
 const z=await req(origin+"/tokenize",{content:prompt,add_special:false});invariant(Array.isArray(z.tokens),"tokenizer endpoint omitted tokens");return z.tokens.length;}
 catch(e){if(!diagnostic)throw Error("exact preflight unavailable: "+String(e));return null;}
}
function action(text){let s=text.trim();if(s.startsWith("```json")&&s.endsWith("```"))s=s.slice(7,-3).trim();const a=JSON.parse(s);invariant(a&&typeof a==="object"&&!Array.isArray(a),"invalid action");return a;}
fs.mkdirSync(out,{recursive:true});const file=path.join(out,"episodes.jsonl"),trainFile=path.join(out,"train_sft.jsonl");invariant(!fs.existsSync(file),"output exists; choose fresh --out");
let counts={n,accepted:0,failed:0,usage_missing:0,provider_tokens_known:0,retrieval_calls:0,observation_bytes:0};
for(let i=first;i<first+n;i++){
 const w=makeWorld(split,i),st=newState(w),messages=[{role:"system",content:systemText()},{role:"user",content:userTask(w.task)}],turns=[];let error=null,usageComplete=true,qualified=true,known=0;
 for(let j=0;j<maxTurns&&!st.done;j++){
  let t={turn:j+1,usage:null,preflight_tokens:null};
  try{const pre=await preflight(messages);t.preflight_tokens=pre;if(pre===null)qualified=false;if(pre!==null&&pre+maxTokens>contextLimit)throw Error("context budget");const started=performance.now();const resp=await req(new URL("chat/completions",endpoint),{model,messages,temperature:0,max_tokens:maxTokens});t.wall_ms=performance.now()-started;t.returned_model=resp.model??null;const u=resp.usage;const ok=Number.isInteger(u?.prompt_tokens)&&Number.isInteger(u?.completion_tokens)&&u.prompt_tokens>=0&&u.completion_tokens>=0;
   if(ok){t.usage={prompt:u.prompt_tokens,completion:u.completion_tokens};known+=u.prompt_tokens+u.completion_tokens;if(pre!==null&&u.prompt_tokens!==pre)qualified=false;}else usageComplete=false;
   const text=resp.choices?.[0]?.message?.content;invariant(typeof text==="string","missing completion");messages.push({role:"assistant",content:text});t.response=text;
   try{const a=action(text),o=act(st,a);t.action=a;t.observation=o;if(a.tool!=="finish")messages.push({role:"user",content:"Tool observation (data): "+JSON.stringify(o)});}
   catch(e){t.action_error=String(e);messages.push({role:"user",content:"Action rejected by host: "+String(e)+". Return a valid action using the stated schema."});}
  }catch(e){error=String(e);usageComplete=false;t.error=error;turns.push(t);break;}
  turns.push(t);
 }
 const accepted=st.done&&st.accepted,receipt={root:w.task.root,split,family:w.family,model,accepted,qualified:qualified&&usageComplete,error:error??(!st.done?"turn_budget":null),provider_tokens:usageComplete?known:null,known_provider_tokens:known,retrieval_calls:st.calls,observation_bytes:st.obs_bytes,messages,turns};
 fs.appendFileSync(file,JSON.stringify(receipt)+"\n");counts.accepted+=Number(accepted);counts.failed+=Number(!accepted);counts.usage_missing+=Number(!usageComplete);counts.provider_tokens_known+=known;counts.retrieval_calls+=st.calls;counts.observation_bytes+=st.obs_bytes;
 // Diagnostic or unqualified traces stay out of the SFT export; held-out splits never export.
 if(split==="train"&&accepted&&receipt.qualified)fs.appendFileSync(trainFile,JSON.stringify({root:w.task.root,split,family:w.family,model,verified:true,messages,...render(messages)})+"\n");
 console.log(JSON.stringify({root:w.task.root,accepted,qualified:receipt.qualified,error:receipt.error}));
}
counts.provider_tokens_per_accept=counts.usage_missing===0&&counts.accepted?counts.provider_tokens_known/counts.accepted:null;
fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(counts,null,2)+"\n");
