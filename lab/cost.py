# encode token maps with plain TCM; save per-pixel bits (Q4) + motion-compensated prediction. usage: cost.py LAB tokens outprefix
import sys,ctypes as C,numpy as np,time
from pathlib import Path
S=Path(sys.argv[1]).resolve(); tok=np.fromfile(sys.argv[2],np.uint8).reshape(-1,384,512); N=len(tok); out=sys.argv[3]
L=C.CDLL(str(S/'work/tcm.so')); u8=C.POINTER(C.c_uint8); i16=C.POINTER(C.c_int16); V=C.c_void_p
L.tcm_open_encode.restype=V; L.tcm_open_encode.argtypes=[C.c_int,C.c_int,C.c_char_p]
L.tcm_encode_prepare.argtypes=[V,u8,i16]; L.tcm_encode_row.argtypes=[V,u8]; L.tcm_finish_map.argtypes=[V]
L.tcm_get_context.argtypes=[V]+[u8]*5; L.tcm_get_bits.argtypes=[V,i16]
L.tcm_finish_stream.argtypes=[V]; L.tcm_get_stream.argtypes=[V,C.POINTER(u8),C.POINTER(C.c_size_t)]
par=' '.join((S/'p158/submissions/tcm_online_nn/encoder_params.txt').read_text().split())
X=L.tcm_open_encode(N,0,par.encode()); assert X
p=lambda a,t=u8:a.ctypes.data_as(t)
bits=np.zeros((N,384,512),np.int16); cm=np.zeros((N,384,512),np.uint8); d=np.zeros((4,384,512),np.uint8); t0=time.time()
for k in range(N):
    m=np.ascontiguousarray(tok[k])
    assert L.tcm_encode_prepare(X,p(m),None)==0
    assert L.tcm_get_context(X,p(d[0]),p(d[1]),p(cm[k]),p(d[2]),p(d[3]))==0
    for y in range(384): assert L.tcm_encode_row(X,p(m[y]))==0
    assert L.tcm_finish_map(X)==0 and L.tcm_get_bits(X,p(bits[k],i16))==0
L.tcm_finish_stream(X); o=u8(); n=C.c_size_t(); L.tcm_get_stream(X,C.byref(o),C.byref(n))
np.save(out+'_bits.npy',bits); np.save(out+'_cm.npy',cm)
print(f'STREAM {n.value} B ({time.time()-t0:.0f}s)')
