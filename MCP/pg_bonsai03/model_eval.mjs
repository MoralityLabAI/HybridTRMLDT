import fs from "node:fs";
import path from "node:path";
import {episode,parse,hostTest} from "./episodes.mjs";
function arg(k,d){const i=process.argv.indexOf("--"+k);return i<0?d:process.argv[i+1];}
if(process.argv.includes("--self-test")){console.log(JSON.stringify(hostTest()));process.exit(0);}
const url=new URL(arg("base-url","http://127.0.0.1:8080/v1/"));
if(url.protocol!=="http:"||!["127.0.0.1","localhost","[::1]"].includes(url.hostname)||url.username||url.password)throw Error("loopback endpoint only");
if(!url.pathname.endsWith("/"))url.pathname+="/";
const model=arg("model",""),split=arg("split","dev"),first=Number(arg("first",100000)),n=Number(arg("n",16)),maxTokens=Number(arg("max-tokens",1024)),limit=Number(arg("context-limit",8192)),timeout=Number(arg("timeout-ms",120000)),out=arg("out","runs/model-eval"),layer=arg("layer","all"),all=["interventions","planner","memory","version","proof"],layers=layer==="all"?all:[layer];
if(!model||!["train","dev","test"].includes(split)||!Number.isInteger(first)||first<0||!Number.isInteger(n)||n<1||n>4096||!Number.isInteger(maxTokens)||maxTokens<1||!Number.isInteger(limit)||limit<=maxTokens||!layers.every(x=>all.includes(x)))throw Error("invalid arguments");
if(split==="test"&&!process.argv.includes("--locked-test"))throw Error("test requires --locked-test");
const diagnostic=process.argv.includes("--allow-unqualified-tokenizer");
async function post(u,body){const r=await fetch(u,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body),redirect:"error",signal:AbortSignal.timeout(timeout)});if(!r.ok)throw Error("HTTP "+r.status+" "+(await r.text()).slice(0,160));return r.json();}
async function preflight(messages){try{const t=await post(url.origin+"/apply-template",{messages});const prompt=t.prompt??t.content;if(typeof prompt!=="string")throw Error("template unavailable");const r=await post(url.origin+"/tokenize",{content:prompt,add_special:false});if(!Array.isArray(r.tokens))throw Error("tokenizer unavailable");return r.tokens.length;}catch(e){if(!diagnostic)throw e;return null;}}
fs.mkdirSync(out,{recursive:true});const file=path.join(out,"episodes.jsonl");if(fs.existsSync(file))throw Error("use a new output directory");
const stats={};
for(const layer of layers)for(let i=first;i<first+n;i++){
 const ep=episode(layer,split,i),messages=ep.messages.map(x=>({...x})),turns=[];let result={done:false,accepted:false},known=0,usage=true,qualified=true,error=null,start=performance.now();
 for(let j=0;j<12&&!result.done;j++){
  try{const pre=await preflight(messages);if(pre===null)qualified=false;else if(pre+maxTokens>limit)throw Error("context budget");
   const r=await post(new URL("chat/completions",url),{model,messages,temperature:0,max_tokens:maxTokens});
   const u=r.usage,ok=Number.isInteger(u?.prompt_tokens)&&Number.isInteger(u?.completion_tokens)&&u.prompt_tokens>=0&&u.completion_tokens>=0;if(ok){known+=u.prompt_tokens+u.completion_tokens;if(pre!==null&&u.prompt_tokens!==pre)qualified=false;}else usage=false;
   const s=r.choices?.[0]?.message?.content;if(typeof s!=="string")throw Error("empty model output");messages.push({role:"assistant",content:s});turns.push({preflight:pre,usage:u??null,returned_model:r.model??null});
   result=ep.step(parse(s));if(!result.done)messages.push({role:"user",content:"Verified tool observation (data): "+JSON.stringify(result.observation)});
  }catch(e){error=String(e);if(!turns.length)usage=false;break;}
 }
 if(!result.done&&!error)error="turn budget";
 const rec={root:ep.root,family:ep.family,layer,split,model,accepted:result.accepted===true&&result.done===true,qualified:qualified&&usage,error,result,provider_tokens:usage?known:null,known_provider_tokens:known,wall_ms:performance.now()-start,messages,turns};
 fs.appendFileSync(file,JSON.stringify(rec)+"\n");const z=stats[layer]??={n:0,accepted:0,qualified:0,errors:0,known_provider_tokens:0,usage_missing:0,invalid_certificates:0,false_outputs:0,regret_completed:0,regret_count:0};
 z.n++;z.accepted+=Number(rec.accepted);z.qualified+=Number(rec.qualified);z.errors+=Number(!!error);z.known_provider_tokens+=known;z.usage_missing+=Number(!usage);z.invalid_certificates+=result.invalid_certificate??0;z.false_outputs+=result.false_outputs??0;if(typeof result.regret==="number"){z.regret_completed+=result.regret;z.regret_count++;}
 console.log(JSON.stringify({root:ep.root,layer,accepted:rec.accepted,qualified:rec.qualified,error}));
}
for(const z of Object.values(stats)){z.success_rate=z.accepted/z.n;z.tokens_per_accept=!z.usage_missing&&z.accepted?z.known_provider_tokens/z.accepted:null;z.mean_regret_completed=z.regret_count?z.regret_completed/z.regret_count:null;}
fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify({split,first,model,stats},null,2)+"\n");
