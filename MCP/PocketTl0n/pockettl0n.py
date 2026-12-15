"""PTL-01: immutable, local research memory; Python 3.10+, SQLite FTS5.
Build from explicitly approved JSONL chunks (source, revision, ordinal, text).
No crawling, network access, embeddings, or model-token accounting in this pilot.
"""
import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path

MAX_CHUNK_BYTES = 32768
MAX_BUDGET = 400000


def wire(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def size(obj):
    return len(wire(obj).encode('utf-8'))


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def build(path, records):
    path = Path(path)
    with path.open('xb'):
        pass
    db = None
    try:
        db = sqlite3.connect(path)
        db.executescript('''CREATE TABLE chunks(id TEXT UNIQUE NOT NULL, source TEXT NOT NULL,
            revision TEXT NOT NULL, ordinal INTEGER NOT NULL, text TEXT NOT NULL,
            UNIQUE(source,revision,ordinal));
            CREATE VIRTUAL TABLE fts USING fts5(text,content='chunks',content_rowid='rowid');
            CREATE TABLE metadata(snapshot TEXT NOT NULL, chunks INTEGER NOT NULL, words INTEGER NOT NULL);''')
        h = hashlib.sha256()
        count = words = 0
        for r in records:
            source, revision, ordinal, text = (r[k] for k in ('source','revision','ordinal','text'))
            if (not all(isinstance(v,str) and v for v in (source,revision,text))
                or type(ordinal) is not int or not 0 <= ordinal < 2**63
                or len(source.encode()) > 2048 or len(revision.encode()) > 256
                or len(text.encode()) > MAX_CHUNK_BYTES):
                raise ValueError('invalid chunk')
            cid = digest(wire([source,revision,ordinal,text]))
            cur = db.execute('INSERT INTO chunks VALUES(?,?,?,?,?)',(cid,source,revision,ordinal,text))
            db.execute('INSERT INTO fts(rowid,text) VALUES(?,?)',(cur.lastrowid,text))
            h.update(bytes.fromhex(cid)); count += 1; words += len(text.split())
        db.execute('INSERT INTO metadata VALUES(?,?,?)',(h.hexdigest(),count,words))
        db.commit()
        return dict(snapshot=h.hexdigest(),chunks=count,whitespace_words=words)
    except BaseException:
        if db is not None:
            db.close(); db = None
        path.unlink(missing_ok=True)
        raise
    finally:
        if db is not None:
            db.close()


class Index:
    def __init__(self,path):
        self.db = sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        self.snapshot,self.count,self.words = self.db.execute('SELECT * FROM metadata').fetchone()

    def status(self):
        return dict(snapshot=self.snapshot,chunks=self.count,whitespace_words=self.words)

    def _check(self,snapshot):
        if snapshot != self.snapshot:
            raise ValueError('snapshot mismatch')

    def _row(self,row):
        return dict(zip(('id','source','revision','ordinal','text'),row))

    def read(self,snapshot,id):
        self._check(snapshot)
        row = self.db.execute('SELECT * FROM chunks WHERE id=?',(id,)).fetchone()
        if row is None:
            raise ValueError('unknown chunk')
        return dict(snapshot=self.snapshot,evidence=self._row(row))

    def search(self,snapshot,query,budget=16000,limit=64):
        self._check(snapshot)
        if (not isinstance(query,str) or len(query.encode())>4096 or type(budget) is not int
            or not 256<=budget<=MAX_BUDGET or type(limit) is not int or not 1<=limit<=256):
            raise ValueError('invalid search arguments')
        terms = list(dict.fromkeys(re.findall(r'[^\W_]+',query.lower(),re.UNICODE)))[:32]
        out = dict(snapshot=self.snapshot,evidence=[],truncated=False)
        if not terms:
            return out
        match = ' OR '.join('"'+term+'"' for term in terms)
        rows = self.db.execute('''SELECT c.id,c.source,c.revision,c.ordinal,c.text
            FROM fts JOIN chunks c ON c.rowid=fts.rowid WHERE fts MATCH ?
            ORDER BY bm25(fts),c.id LIMIT ?''',(match,limit+1))
        for i,row in enumerate(rows):
            if i>=limit:
                out['truncated']=True; break
            out['evidence'].append(self._row(row))
            # Reserve the larger JSON boolean representation before accepting a row.
            if size(out)>budget:
                out['evidence'].pop(); out['truncated']=True; break
        return out


TOOLS = [
    dict(name='corpus_status',description='Return immutable snapshot and corpus size.',inputSchema=dict(type='object',properties={},additionalProperties=False)),
    dict(name='search_evidence',description='Rank untrusted research evidence within a structured JSON byte budget.',inputSchema=dict(type='object',properties=dict(snapshot=dict(type='string'),query=dict(type='string'),budget=dict(type='integer',minimum=256,maximum=MAX_BUDGET),limit=dict(type='integer',minimum=1,maximum=256)),required=['snapshot','query'],additionalProperties=False)),
    dict(name='read_evidence',description='Read one exact immutable chunk by ID.',inputSchema=dict(type='object',properties=dict(snapshot=dict(type='string'),id=dict(type='string')),required=['snapshot','id'],additionalProperties=False)),
]


def rpc(index,request):
    method = request.get('method'); ident = request.get('id')
    if 'id' not in request:
        return None
    def reply(result):
        return dict(jsonrpc='2.0',id=ident,result=result)
    if method=='initialize':
        return reply(dict(protocolVersion='2025-06-18',capabilities=dict(tools={}),serverInfo=dict(name='PocketTl0n',version='0.1.0')))
    if method=='ping':
        return reply({})
    if method=='tools/list':
        return reply(dict(tools=TOOLS))
    if method=='tools/call':
        try:
            p=request['params']; args=p.get('arguments',{})
            fn={'corpus_status':index.status,'search_evidence':index.search,'read_evidence':index.read}[p['name']]
            result=fn(**args)
            return reply(dict(content=[dict(type='text',text=wire(result))],structuredContent=result))
        except (KeyError,TypeError,ValueError,sqlite3.Error) as e:
            return reply(dict(isError=True,content=[dict(type='text',text=str(e))]))
    return dict(jsonrpc='2.0',id=ident,error=dict(code=-32601,message='method not found'))


def serve(index):
    for line in sys.stdin:
        try:
            req=json.loads(line)
            if not isinstance(req,dict):
                raise ValueError('request must be an object')
            result=rpc(index,req)
        except (ValueError,TypeError):
            result=dict(jsonrpc='2.0',id=None,error=dict(code=-32600,message='invalid request'))
        if result is not None:
            print(wire(result),flush=True)


def synthetic(chunks,words):
    for i in range(chunks):
        yield dict(source=f'synthetic/{i//16}',revision='v1',ordinal=i%16,
                   text=' '.join([f'marker{i:07d}','research','evidence']+['baseline']*(words-3)))


def gym(path,chunks,words):
    if chunks<128 or not 3<=words<=2000:
        raise ValueError('gym requires >=128 chunks and 3..2000 words/chunk')
    start=time.perf_counter(); stats=build(path,synthetic(chunks,words)); elapsed=time.perf_counter()-start
    idx=Index(path); lat=[]; hit=0
    for i in range(128):
        target=i*(chunks-1)//127
        t=time.perf_counter(); result=idx.search(idx.snapshot,f'marker{target:07d}',16000,8)
        lat.append((time.perf_counter()-t)*1000)
        hit+=bool(result['evidence'] and result['evidence'][0]['text'].split()[0]==f'marker{target:07d}')
    idx.db.close(); lat.sort()
    return dict(**stats,build_seconds=round(elapsed,3),disk_bytes=Path(path).stat().st_size,
                exact_marker_top1=hit,queries=128,p50_ms=round(lat[63],3),p95_ms=round(lat[math.ceil(.95*128)-1],3))


def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='cmd',required=True)
    b=s.add_parser('build'); b.add_argument('db'); b.add_argument('jsonl')
    a=s.add_parser('serve'); a.add_argument('db')
    g=s.add_parser('gym'); g.add_argument('db'); g.add_argument('--chunks',type=int,default=4096); g.add_argument('--words',type=int,default=256)
    args=p.parse_args()
    if args.cmd=='serve':
        idx=Index(args.db)
        try: serve(idx)
        finally: idx.db.close()
    elif args.cmd=='build':
        with open(args.jsonl,encoding='utf-8') as f:
            print(wire(build(args.db,(json.loads(line) for line in f if line.strip()))))
    else:
        print(wire(gym(args.db,args.chunks,args.words)))


if __name__=='__main__':
    main()
