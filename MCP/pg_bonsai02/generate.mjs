import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { trajectory, replay, bytes, invariant } from "./core.mjs";
function arg(k, fallback){const i=process.argv.indexOf("--"+k);return i<0?fallback:process.argv[i+1];}
const mode=process.argv[2]||"generate", dir=arg("out","runs/pg02"), split=arg("split","train"), n=Number(arg("n",split==="train"?4096:split==="dev"?512:1024)), first=Number(arg("first",0));
function hash(x){return crypto.createHash("sha256").update(x).digest("hex");}
if(mode==="verify-pretrain"){
 const base=arg("dir",fileURLToPath(new URL("./pretrain/",import.meta.url)));
 const m=JSON.parse(fs.readFileSync(path.join(base,"manifest.json"),"utf8"));let count=0,total=0;const seen=new Set(),checks=[];
 for(const f of m.files){
  const filename=path.join(base,path.basename(f.path)),raw=fs.readFileSync(filename,"utf8"),rows=raw.trimEnd().split("\n").map(JSON.parse);
  invariant(bytes(raw)===f.utf8_bytes&&rows.length===f.rows,"shard shape");
  for(const r of rows){const i=Number(r.root.split("/").at(-1));invariant(r.split==="train"&&r.verified&&!seen.has(r.root),"split or duplicate");seen.add(r.root);const t=trajectory("train",i).rec;replay(t);invariant(r.text===t.text&&JSON.stringify(r.assistant_spans)===JSON.stringify(t.assistant_spans),"record mismatch");count++;total+=bytes(r.text);}
  checks.push({file:f.path,sha256:hash(raw),rows:rows.length});
 }
 invariant(count===m.totals.roots&&total===m.totals.text_bytes,"manifest totals");console.log(JSON.stringify({verified:count,text_bytes:total,checks},null,2));
}else if(mode==="generate"){
 invariant(["train","dev","test"].includes(split)&&Number.isSafeInteger(n)&&n>0&&Number.isSafeInteger(first)&&first>=0,"bad arguments");
 invariant(split!=="test"||process.argv.includes("--locked-test"),"test generation requires --locked-test");
 const out=path.join(dir,split);fs.mkdirSync(out,{recursive:true});let rows=[],nav=[],dpo=[],count=0,total=0,files=[];
 function save(name,items){const s=items.map(JSON.stringify).join("\n")+"\n";fs.writeFileSync(path.join(out,name),s);files.push({file:name,rows:items.length,bytes:bytes(s),sha256:hash(s)});}
 function flush(){if(!rows.length)return;const j=String(Math.floor((count-1)/256)).padStart(5,"0");save("outer-"+j+".jsonl",rows);save("nav-"+j+".jsonl",nav);if(split==="train")save("dpo-"+j+".jsonl",dpo);rows=[];nav=[];dpo=[];}
 for(let i=first;i<first+n;i++){const t=trajectory(split,i);replay(t.rec);rows.push(t.rec);nav.push(t.nav);if(split==="train")dpo.push(t.dpo);total+=bytes(t.rec.text);count++;if(rows.length===256)flush();}
 flush();const manifest={format:"pg02-synthetic-navigation-v2",split,first,n,text_bytes:total,verified:count,files,core_sha256:hash(fs.readFileSync(new URL("./core.mjs",import.meta.url))),dpo_scope:"same observed prefix, terminal answer only"};
 fs.writeFileSync(path.join(out,"manifest.json"),JSON.stringify(manifest,null,2)+"\n");console.log(JSON.stringify({split,n,verified:count,text_bytes:total,output:out}));
}else throw Error("unknown mode");
