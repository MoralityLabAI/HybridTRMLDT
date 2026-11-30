import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import {fileURLToPath} from "node:url";
import {bench} from "./interventions.mjs";
import {benchmark} from "./planner.mjs";
import {proofBench,memoryBench} from "./certified_memory.mjs";
import {versionBench} from "./version_space.mjs";
import {allocationBench} from "./allocator.mjs";
import {examples,packed} from "./export.mjs";
const root=path.dirname(fileURLToPath(import.meta.url));
const mode=process.argv[2]||"verify";
if(mode==="verify"){
 const manifest=JSON.parse(fs.readFileSync(path.join(root,"pretrain/manifest.json"),"utf8"));
 const iterator=examples();let total=0,textBytes=0,assistantChars=0,groups=new Set(),roots=new Set();
 for(const f of manifest.files){const raw=fs.readFileSync(path.join(root,f.path));const blob=crypto.createHash("sha1").update("blob "+raw.length+"\0").update(raw).digest("hex");if(blob!==f.blob_sha||raw.length!==f.utf8_bytes)throw Error("blob mismatch "+f.path);const lines=raw.toString("utf8").trimEnd().split("\n");
 if(lines.length!==f.rows)throw Error("row count");for(const line of lines){const r=JSON.parse(line),x=iterator.next();if(x.done||JSON.stringify(packed(x.value))!==line)throw Error("generator mismatch "+r.root);if(roots.has(r.root)||r.split!=="train")throw Error("custody");roots.add(r.root);groups.add(r.group);total++;textBytes+=Buffer.byteLength(r.text);assistantChars+=r.assistant_spans.reduce((s,[a,b])=>s+b-a,0);}}
 if(!iterator.next().done||total!==manifest.totals.rows||textBytes!==manifest.totals.text_utf8_bytes||groups.size!==manifest.totals.source_groups||assistantChars!==manifest.totals.assistant_characters)throw Error("manifest totals mismatch");
 console.log(JSON.stringify({verified:total,groups:groups.size,textBytes,assistantChars}));
}else if(mode==="benchmark"){
 const out=process.argv[3]||path.join(root,"runs","benchmark");fs.mkdirSync(out,{recursive:true});
 for(const [name,run] of [["interventions",()=>bench(576)],["planner",()=>benchmark(384)],["proofs",()=>proofBench(96)],["memory",()=>memoryBench(96)],["version_space",()=>versionBench(192)],["allocator",allocationBench]]){
 const receipt=run();fs.writeFileSync(path.join(out,name+".json"),JSON.stringify(receipt,null,2)+"\n");console.log(name+" complete");}
}else throw Error("usage: node campaign.mjs verify | benchmark [out]");
