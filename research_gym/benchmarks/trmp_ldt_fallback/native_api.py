"""Shared minimal native binding for the standalone gym."""
import ctypes as C, random, time
from pathlib import Path
import numpy as np
lib=C.CDLL(str(Path(__file__).with_name('native.so')))
P=C.c_void_p; I=C.c_int
for name,args,ret in [('native_new',[I],P),('native_free',[P],None),('native_solve_hint',[P,I,I,P,P,I,P],I),('native_version',[],C.c_char_p),('search_new',[I,I,P,C.c_uint64,C.c_double],P),('search_free',[P],None),('search_advance',[P,I,P],None),('search_check',[P],I),('search_answer',[P,P],None)]:
    f=getattr(lib,name);f.argtypes=args;f.restype=ret
clock=time.process_time_ns
def formula(seed,n,d):
    r=random.Random(seed);rows=set()
    while len(rows)<round(n*d):rows.add(tuple(x if r.randrange(2) else -x for x in sorted(r.sample(range(1,n+1),3))))
    return np.ascontiguousarray(sorted(rows),dtype=np.int32)
