// CPU-only: node MCP/PocketTl0n/tests/tonal_cascade.test.cjs
const fs=require('node:fs'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'..','mcp_explorer_ui.py'),'utf8');
const block=source.match(/\/\* TONAL_CASCADE_BEGIN \*\/([\s\S]*?)\/\* TONAL_CASCADE_END \*\//);
if(!block)throw Error('missing cascade');
const script=source.match(/<script>\n([\s\S]*?)<\/script>/);
new Function(script[1]);
const make=new Function(block[1].replace('const tonalCascade=createTonalCascade(window);','')+'\nreturn createTonalCascade;')();
async function testCascade(make) {
  let checks=0;
  const assert=(v,m)=>{if(!v)throw Error(m);checks++;};
  let timers=new Map(),tid=0,created=0,started=0,stopped=0,ctxCount=0,events={};
  const el=()=>({style:{},setAttribute(){},appendChild(){},textContent:''});
  const els=Object.fromEntries(['tc-enable','tc-replay','tc-notes','tc-status'].map(k=>[k,el()]));
  const doc={hidden:false,getElementById:k=>els[k],createElement:el,addEventListener:(k,f)=>events[k]=f};
  const param=()=>({value:0,cancelScheduledValues(){},setTargetAtTime(){},setValueAtTime(){},linearRampToValueAtTime(){},exponentialRampToValueAtTime(){}});
  class AC {
    constructor(){ctxCount++;this.state='suspended';this.currentTime=1;this.destination={};}
    async resume(){this.state='running';}
    createGain(){return {gain:param(),connect(){},disconnect(){}};}
    createOscillator(){created++;return {frequency:param(),connect(){},disconnect(){},start(){started++;},stop(){stopped++;}};}
  }
  const env={document:doc,AudioContext:AC,addEventListener:(k,f)=>events[k]=f,setTimeout:f=>{timers.set(++tid,f);return tid;},clearTimeout:n=>timers.delete(n)};
  const flush=()=>{const a=[...timers.values()];timers.clear();a.forEach(f=>f());};
  const t=make(env);
  assert(t.plan('unknown')===null,'unknown kind');
  assert(t.plan('constructor')===null,'prototype key');
  for(const k of ['gallery','focus','pack','fold','note','error']){
    const p=t.plan(k,'x');assert(JSON.stringify(p)===JSON.stringify(t.plan(k,'x')),'stable '+k);
    assert(p.notes.length<=5 && p.notes.every(n=>n.hz>=180 && n.hz<=880 && n.offset+n.duration<1),'bounded '+k);
  }
  assert(t.plan('gallery',0).notes[0].midi!==t.plan('gallery',4).notes[0].midi,'gallery pitch');
  t.emit('focus','a');flush();assert(ctxCount===0 && created===0,'default silent');
  assert(await t.toggle(),'gesture enables');
  assert(created===4 && started===4,'enable plays last');
  t.emit('gallery',2);t.emit('fold','x');assert(timers.size===1,'debounce');
  let n=created;flush();assert(created-n===4,'last cue wins');
  t.emit('pack');doc.hidden=true;events.visibilitychange();flush();assert(timers.size===0,'hide cancels');
  n=created;t.emit('note');flush();assert(created===n,'hidden silent');
  doc.hidden=false;t.replay();assert(created-n===3,'explicit replay');
  assert(t.setVolume(10)===.5 && t.setVolume(-1)===0 && t.setVolume('bad')===0,'volume clamp');
  assert((await t.toggle())===false,'mute');
  n=created;t.emit('pack');flush();assert(created===n,'mute silent');
  assert(stopped>=started,'scheduled release');
  const missing=make({...env,AudioContext:undefined});assert(!(await missing.toggle()),'unsupported audio');
  return checks;
}
testCascade(make).then(n=>console.log('Tonal cascade checks: '+n+' passed')).catch(e=>{console.error(e);process.exitCode=1;});
