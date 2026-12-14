// CPU-only: node MCP/PocketTl0n/tests/tonal_cascade.test.cjs
const fs=require('node:fs'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'..','mcp_explorer_ui.py'),'utf8');
const block=source.match(/\/\* TONAL_CASCADE_BEGIN \*\/([\s\S]*?)\/\* TONAL_CASCADE_END \*\//);
if(!block)throw Error('missing cascade');
const script=source.match(/<script>\n([\s\S]*?)<\/script>/);
new Function(script[1]);
const make=new Function(block[1].replace('const tonalCascade=createTonalCascade(window);','')+'\nreturn createTonalCascade;')();
const tensorBlock=source.match(/\/\* TENSOR_INSTRUMENT_BEGIN \*\/([\s\S]*?)\/\* TENSOR_INSTRUMENT_END \*\//);
if(!tensorBlock)throw Error('missing tensor instrument');
const makeTensor=new Function(tensorBlock[1]+'\nreturn createTensorInstrument;')();
const uiBlock=source.slice(source.indexOf('function renderTensorInstrumentHtml(res) {'),source.indexOf('function renderPackResultsHtml(res) {'));
const escBlock=source.slice(source.indexOf('function esc(s) {'),source.indexOf('function fmtNum(n) {'));
const makeUI=new Function('tensorInstrument','APP','document','tonalCascade',
  escBlock+'\n'+uiBlock+'\nreturn {renderTensorInstrumentHtml,updateTensorInstrument};');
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

  const ti=makeTensor();
  const m=ti.build({...receipt,hipporag_ppr:{top_ppr_nodes:[{id:'a',repo:'R'},{id:'shared',repo:'S'}]},
    kv_block_receipt:{blocks:[{tier:'mandatory',block_id:'shared',repo:'T'},{tier:'protected',block_id:'b',repo:'R'},
      {tier:'relational_header',block_id:'c',repo:'ignored'}]}});
  assert(m.rows.length===10&&m.axes[0].values.length===4,'actual receipt paths, dedup and bounded model');
  assert(m.axes.map(a=>a.name).join(',')==='path,step,evidence,relation,repository','five named axes');
  assert(m.rows.every(r=>r.v===1&&r.c.length===5),'binary incidence');
  assert(new Set(m.rows.map(r=>JSON.stringify(r.c))).size===m.rows.length,'unique coordinates');
  assert(m.axes[4].values.includes(false)&&m.axes[4].values.includes(null),'conflicting and missing provenance explicit');
  assert(m.rows.filter(r=>m.axes[2].values[r.c[2]]==='shared').every(r=>m.axes[4].values[r.c[4]]===false),'conflict propagated by exact identity');
  assert(!m.axes[4].values.includes('ignored'),'structural headers excluded');
  assert(ti.build({hipporag_ppr:{top_ppr_nodes:[{id:'a',repo:'R'}]}}).rows.length===0,'no fabricated paths');
  const idx=ti.operate(m,'index',{fixed:m.rows[0].c});
  assert(idx.scalar===1&&idx.shape.length===0,'present coordinate scalar');
  const absent=[...m.rows[0].c];absent[0]=1;
  assert(ti.operate(m,'index',{fixed:absent}).scalar===0,'absent coordinate scalar');
  assert(!!ti.operate(m,'index',{fixed:[-1,-1,-1,-1,-1]}).error,'index requires all coordinates');
  const slice=ti.operate(m,'slice',{fixed:[0,-1,-1,-1,-1]});
  assert(slice.rows.length===3&&slice.shape.length===4&&slice.axes[0].name==='step','slice reduces order');
  const empty=ti.operate(m,'slice',{fixed:[1,-1,m.rows[0].c[2],-1,-1]});
  assert(empty.rows.length===0,'empty slice');
  const perm=ti.operate(m,'permute',{front:4});
  const back=perm.rows.map(r=>JSON.stringify([...r.c.slice(1),r.c[0]])).sort();
  assert(perm.axes[0].name==='repository'&&JSON.stringify(back)===JSON.stringify(m.rows.map(r=>JSON.stringify(r.c)).sort()),'permutation invertible');
  const gram=ti.operate(m,'contract');
  const val=(i,j)=>gram.rows.find(r=>r.c[0]===i&&r.c[1]===j)?.v||0;
  assert(val(0,0)===3&&val(1,1)===2&&val(2,2)===3&&val(3,3)===2,'Gram diagonal');
  assert(val(0,1)===1&&val(1,0)===1&&val(0,3)===0&&val(0,2)===1,'Gram exact intersections');
  assert(gram.rows.every(r=>val(r.c[1],r.c[0])===r.v),'Gram symmetric');
  const outer=ti.operate(m,'outer',{a:0,b:1});
  assert(outer.rows.length===6&&outer.rows.every(r=>r.v===1)&&outer.shape.length===2,'Cartesian product');
  assert(outer.rows.every(r=>m.rows.some(x=>x.c[0]===0&&x.c[2]===r.c[0])&&m.rows.some(x=>x.c[0]===1&&x.c[2]===r.c[1])),'outer coordinates exact');
  const dec=ti.operate(m,'decompose');
  assert(dec.terms===4&&JSON.stringify(dec.rows)===JSON.stringify(m.rows),'exact fiber reconstruction');
  assert(!!ti.operate(m,'outer',{a:99,b:0}).error&&!!ti.operate(m,'permute',{front:5}).error,'invalid operations rejected');
  const many=ti.build({pathrag:{relational_paths:Array.from({length:20},(_,i)=>({nodes:['id'+i,'x','y'],edge_types:['supports','proves']}))}});
  assert(many.rows.length===36&&many.axes[0].values.length===12,'model bounded 12x3');
  assert(ti.operate(many,'contract').rows.length<=144,'Gram bounded 12x12');
  assert(JSON.stringify(m)===JSON.stringify(ti.build({...receipt,hipporag_ppr:{top_ppr_nodes:[{id:'a',repo:'R'},{id:'shared',repo:'S'}]},
    kv_block_receipt:{blocks:[{tier:'mandatory',block_id:'shared',repo:'T'},{tier:'protected',block_id:'b',repo:'R'},
      {tier:'relational_header',block_id:'c',repo:'ignored'}]}})),'tensor deterministic');
  for(const r of [idx,slice,empty,perm,gram,outer,dec]){
    const p=t.planTensor(r);
    assert(p.notes.length<=9&&p.notes.every(n=>n.offset+n.duration<1&&n.hz>=180&&n.hz<=880),'bounded tensor score '+r.op);
    assert(JSON.stringify(p)===JSON.stringify(t.planTensor(r)),'stable tensor score '+r.op);
  }
  assert(t.planTensor(idx).notes[0].midi!==t.planTensor(ti.operate(m,'index',{fixed:absent})).notes[0].midi,'audible index 0/1');
  assert(t.planTensor(gram).lanes===2&&t.planTensor(outer).lanes===2,'matrix dyads');
  assert(t.planTensor({error:'bad'})===null,'no invalid score');
  n=created;t.emitTensor(gram);flush();assert(created===n,'tensor stays muted');
  assert(await t.toggle(),'gesture enables tensor');
  assert(created-n===8,'bounded dyad schedule');
  await t.toggle();

  const unsafe='<img src=x onerror=alert(1)>';
  const uiReceipt={pathrag:{relational_paths:[{nodes:[unsafe,'shared'],edge_types:['supports']},{nodes:['b','shared'],edge_types:['depends_on']}]},
    hipporag_ppr:{top_ppr_nodes:[{id:unsafe,repo:unsafe}]}};
  const fields=Object.fromEntries(['ti-op','ti-output','ti-play','ti-fixed','ti-permute','ti-outer','ti-front','ti-a','ti-b',
    ...Array.from({length:5},(_,i)=>'ti-axis-'+i)].map(k=>[k,{value:'0',hidden:false,disabled:false,innerHTML:'',textContent:''}]));
  let played=[];
  const app={lastPackResult:uiReceipt};
  const ui=makeUI(ti,app,{getElementById:id=>fields[id]}, {emitTensor:r=>played.push(r)});
  const html=ui.renderTensorInstrumentHtml(uiReceipt);
  assert(html.includes('id="ti-op"')&&html.includes('id="ti-play"'),'interactive controls rendered');
  assert(!html.includes(unsafe)&&html.includes('&lt;img'),'escaped evidence and provenance options');
  assert(html.includes('value="1" selected>Path 2'),'default distinct second path');
  assert(ui.renderTensorInstrumentHtml({}).includes('enable PathRAG'),'empty receipt guidance');
  fields['ti-op'].value='slice';
  for(let i=0;i<5;i++)fields['ti-axis-'+i].value='-1';
  ui.updateTensorInstrument();
  assert(!fields['ti-fixed'].hidden&&fields['ti-permute'].hidden&&fields['ti-outer'].hidden,'slice controls');
  assert(!fields['ti-output'].innerHTML.includes(unsafe)&&fields['ti-output'].innerHTML.includes('&lt;img'),'escaped result table');
  assert(played.length===0,'preview does not auto-play');
  fields['ti-op'].value='index';
  ui.updateTensorInstrument(true);
  assert(fields['ti-play'].disabled&&played.length===0,'incomplete index cannot play');
  const uiModel=ti.build(uiReceipt);
  uiModel.rows[0].c.forEach((c,i)=>fields['ti-axis-'+i].value=String(c));
  ui.updateTensorInstrument(true);
  assert(!fields['ti-play'].disabled&&played.length===1&&played[0].scalar===1,'explicit scalar playback');
  fields['ti-op'].value='permute';fields['ti-front'].value='4';
  ui.updateTensorInstrument();
  assert(fields['ti-fixed'].hidden&&!fields['ti-permute'].hidden&&fields['ti-outer'].hidden,'permutation controls');
  fields['ti-op'].value='outer';fields['ti-a'].value='0';fields['ti-b'].value='1';
  ui.updateTensorInstrument(true);
  assert(fields['ti-fixed'].hidden&&fields['ti-permute'].hidden&&!fields['ti-outer'].hidden&&played[1].rows.length===4,'outer product controls and explicit score');
  fields['ti-op'].value='contract';ui.updateTensorInstrument(true);
  assert(fields['ti-outer'].hidden&&played[2].rows.some(r=>r.c[0]===0&&r.c[1]===1&&r.v===1),'contraction through UI');
  return checks;
}
testCascade(make).then(n=>console.log('Tonal cascade checks: '+n+' passed')).catch(e=>{console.error(e);process.exitCode=1;});
