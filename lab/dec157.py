# token decode only of PR #157 (adapted from its dz_inflate.py), CPU. usage: dec157.py LAB
import os, sys, tempfile, zipfile, time
from pathlib import Path
S=Path(sys.argv[1]).resolve(); D=S/'p157/submissions/darskkaa_dz'; V=D/'vendor'
sys.path[:0]=[str(V),str(D),str(V/'external/pr141')]
import brotli, torch, numpy as np
import dz_hpac, dz_tokens, dzformat, dz_mc
from canonical.inflate_canonical import install_rp1_shim
install_rp1_shim()
from decoder import numerics
from container import token_decode
from container.payload_format import split_inner_payload
p=(S/'x157/p').read_bytes()
flags,hs,ss,cb,mc,tail=dzformat.unpack(p)
core,trailer=split_inner_payload(tail)
def hook():
    from runtime import residual_archive as ra
    c=len(ra.FIXED_MAGIC)+2+ra.packed_length(ra.FIXED_STATES*ra.NUM_CLASSES,ra.FIXED_BITS)-len(ra.FIXED_MAGIC)
    res=ra.FIXED_MAGIC+core[:c]
    if flags&1:
        from runtime import ihs2
        from runtime.f26_inflate import _load_renderer as load
        hp=dz_hpac.decode(hs,ihs2,ihs2.layout_from_runtime(load(V/'external/pr141/cpr1')))
    else: hp=brotli.decompress(hs)
    parts=ra.ResidualArchiveParts(semantic_blob=b'',carrier_blob=b'',hpac_blob=hp,token_stream=core[c:],table=ra._decode_fixed_table(res),schema=ra.FIXED_SCHEMA,residual_payload=res,compressed_models=b'',compensation_blob=None)
    ra.read_residual_archive=lambda _:parts
token_decode.POST_PURGE_HOOKS.append(hook)
t0=time.time(); n=[0]; oc=dz_mc.composite
def comp(prev,*a):
    n[0]+=1
    if n[0]%50==1: print(n[0],f'{time.time()-t0:.0f}s',torch.bincount(prev.flatten(),minlength=5).tolist(),flush=True)
    return oc(prev,*a)
dz_mc.composite=comp
os.chdir(V)
with tempfile.TemporaryDirectory() as t:
    sh=Path(t)/'archive.zip'
    with zipfile.ZipFile(sh,'w') as z: z.writestr('p',tail)
    tok,info=dz_tokens.decode_tokens(sh,V/'external/pr141',mc,'cpu')
tok.numpy().tofile(S/'work/tokens.u8')
print('MATCH' if info['decoded_token_sha256'].startswith('bb4e302afd794a98') else 'MISMATCH',info)
