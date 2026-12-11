"""Synthetic MCP/HTTP protocol tests. No external inference or private archive."""
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

try:
    from .yarn_bridge import Bridge, BridgeError, HindsightRecall, StdioPeer, memory_result
except ImportError:
    from yarn_bridge import Bridge, BridgeError, HindsightRecall, StdioPeer, memory_result


SCRIPT = '''import json,sys
for line in sys.stdin:
    m=json.loads(line)
    if 'id' not in m: continue
    method=m['method']; p=m.get('params',{})
    if method=='initialize': r={'protocolVersion':'2025-06-18'}
    elif method=='tools/list': r={'tools':[{'name':n,'inputSchema':{'type':'object'}} for n in ['archive_status','search','get_conversation','ingest_export','distill_yarn','corpus_status']]}
    elif method=='tools/call': r={'structuredContent':{'name':p['name'],'args':p.get('arguments',{}),'cite':'[c:fixture01]','home':'/private/archive'},'isError':False}
    else: r={}
    print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':r}),flush=True)
'''


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.peer = StdioPeer([sys.executable, '-u', '-c', SCRIPT], timeout=2)
        self.addCleanup(self.peer.close)
        self.bridge = Bridge(self.peer)

    def test_tools_allowlist(self):
        names = {t['name'] for t in self.bridge.tools}
        self.assertEqual(names, {'yarn_status','yarn_recall','yarn_get_conversation'})
        for name in ('ingest_export','yarn_ingest_export','distill_yarn','yarn_distill_yarn'):
            with self.assertRaises(BridgeError): self.bridge.call(name,{})

    def test_citations_and_query_cap(self):
        result = self.bridge.call('yarn_recall',{'query':'abandoned proof','limit':999})['structuredContent']
        self.assertEqual(result['trust'],'unverified_history')
        self.assertEqual(result['data']['cite'],'[c:fixture01]')
        self.assertEqual(result['data']['args']['limit'],8)
        self.assertNotIn('home',self.bridge.call('yarn_status',{})['structuredContent']['data'])

    def test_conversation_cap(self):
        r=self.bridge.call('yarn_get_conversation',{'conversation':'fixture01','max_tokens':99999})
        self.assertEqual(r['structuredContent']['data']['args']['max_tokens'],1024)

    def test_byte_limit(self):
        with self.assertRaises(BridgeError): memory_result('yarn',{'text':'界'*6000})

    def test_error_is_sanitized(self):
        r=self.bridge.dispatch({'id':5,'method':'tools/call','params':{'name':'yarn_recall','arguments':{'query':'x'*9000}}})
        self.assertTrue(r['result']['isError']); self.assertNotIn('xxxx',json.dumps(r))

    def test_pocket_passthrough(self):
        class Pocket:
            tools=[{'name':'corpus_status','inputSchema':{}}]
            def request(self, method, params): return {'method':method,'params':params}
        b=Bridge(self.peer,pocket=Pocket())
        self.assertEqual(b.call('corpus_status',{}),{'method':'tools/call','params':{'name':'corpus_status','arguments':{}}})

    def test_hindsight_local_read(self):
        calls=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append((self.path,json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                if self.path.endswith('/recall'):
                    self.send_response(200); self.end_headers(); self.wfile.write(b'{"results":[{"id":"m1","text":"fixture"}]}')
                else:
                    self.send_response(404); self.end_headers()
            def log_message(self,*args): pass
        server=HTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        b=Bridge(self.peer,hindsight=HindsightRecall(server.server_port,'research'))
        r=b.call('yarn_hindsight_recall',{'query':'history'})['structuredContent']
        self.assertEqual(r['data']['results'][0]['id'],'m1')
        self.assertEqual(calls,[('/v1/default/banks/research/memories/recall',{'query':'history'})])
        with self.assertRaises(BridgeError): b.call('yarn_hindsight_recall',{'query':'history','bank':'other'})
        with self.assertRaises(ValueError): HindsightRecall(server.server_port,'../other')

    def test_upstream_timeout(self):
        with self.assertRaises(BridgeError):
            StdioPeer([sys.executable,'-c','import time; time.sleep(5)'],timeout=.1)


if __name__=='__main__': unittest.main()
