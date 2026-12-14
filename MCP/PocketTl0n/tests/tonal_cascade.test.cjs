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
  const el=()=>({style:{},classList:{toggle(){}},setAttribute(){},appendChild(){},textContent:''});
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

  const receipt={pathrag:{relational_paths:[
    {nodes:['a','shared','b'],edge_types:['depends_on','proves']},
    {nodes:['c','shared'],edge_types:['contradicts']},
    {nodes:['a','shared','b'],edge_types:['depends_on','proves']},
    {nodes:['shared','d','e'],edge_types:['reproduces','supports']},
    {nodes:['overflow','unused'],edge_types:['proves']}
  ]}};
  const p=t.planPaths(receipt);
  assert(p.lanes===3&&p.notes.length===8,'three real unique lanes');
  assert(p.sharedCount===1&&p.notes.filter(n=>n.shared).length===3,'shared exact ID');
  const shared=p.notes.filter(n=>n.shared);
  assert(shared.every(n=>n.midi===shared[0].midi),'shared pitch');
  assert(p.notes.every(n=>!('id' in n)&&n.hz>=180&&n.hz<=880&&n.offset+n.duration<=1),'bounded sanitized score');
  assert(p.notes.filter(n=>n.lane===0).map(n=>n.edge).join(',')==='start,depends_on,proves','ordered typed edges');
  assert(Math.abs((p.notes[1].offset-p.notes[0].offset)-.26)<1e-9,'dependency timing');
  assert(JSON.stringify(p)===JSON.stringify(t.planPaths(receipt)),'path determinism');
  assert(t.planPaths({pathrag:{relational_paths:[{nodes:['a','b'],edge_types:[]},{nodes:['a','a'],edge_types:['supports']}]}})===null,'invalid paths omitted');
  assert(t.planPaths({hipporag_ppr:{top_ppr_nodes:[{id:'a'},{id:'b'}]}})===null,'no fabricated edges');
  const unknown=t.planPaths({pathrag:{relational_paths:[{nodes:['a','b'],edge_types:['constructor']}]}});
  assert(unknown.notes[1].edge==='other'&&unknown.notes[1].offset===.25,'unknown edge neutral');
  const fold=t.planPaths({...receipt,folded_branch:{branch_id:'x'}});
  assert(fold.folded&&fold.label.startsWith('Fold /'),'fold context preserved');
  n=created;t.emitPaths(receipt);flush();assert(n===created,'polyphony stays muted');
  assert(await t.toggle(),'enable polyphony');
  assert(created-n===8,'polyphonic schedule');
  n=created;t.replay();assert(created-n===8,'polyphonic replay');
  doc.hidden=true;events.visibilitychange();n=created;t.emitPaths(receipt);flush();assert(created===n,'hidden score silent');
  doc.hidden=false;await t.toggle();
  let resolveResume;
  class DelayedAC extends AC{resume(){return new Promise(r=>{resolveResume=()=>{this.state='running';r();};});}}
  const delayed=make({...env,AudioContext:DelayedAC});
  const enable=delayed.toggle();assert(await delayed.toggle()===false,'cancel pending opt-in');
  resolveResume();assert(await enable===false,'stale resume cannot enable');
  return checks;
}
testCascade(make).then(n=>console.log('Tonal cascade checks: '+n+' passed')).catch(e=>{console.error(e);process.exitCode=1;});
