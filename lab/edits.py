"""Exact SegNet effect of every plausible single token edit.

For each frame, list candidate edits of the token map and run the real renderer + SegNet once per candidate, so the
change in wrong pixels is measured over the whole frame (round 1 showed that a local window misses ~2/3 of the damage).
  A  tokens on/next to pixels that are currently wrong  -> may REMOVE SegNet errors
  B  single tokens the coder finds expensive            -> may save bits
  C  small innovations vs the motion-compensated map    -> may save bits
usage: edits.py LAB out.npz SHARD NSHARDS [MAXSEC] [FRAMES]   (cwd = LAB/work)
"""
import os,sys,time,numpy as np,torch
from pathlib import Path
from scipy import ndimage as ndi
S=Path(sys.argv[1]).resolve(); R=Path(os.environ.get('COMMA_REPO',Path.home()/'Projects/comma_video_compression_challenge'))
sys.path[:0]=[str(S/'p157/submissions/darskkaa_dz'),str(R)]
import dz_render,dzformat
from modules import SegNet,segnet_sd_path
from safetensors.torch import load_file
H,W=384,512; dev=torch.device(os.environ.get('LAB_DEVICE','mps')); BS=int(os.environ.get('LAB_BATCH',8))
out,shard,ns=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); maxsec=float(sys.argv[5]) if len(sys.argv)>5 else 1e9
T=np.fromfile('tokens.u8',np.uint8).reshape(-1,H,W); G=np.load('gt.npy',mmap_mode='r'); B=np.load('base_bits.npy',mmap_mode='r'); CM=np.load('base_cm.npy',mmap_mode='r')
frames=list(range(shard,len(T),ns))[:int(sys.argv[6]) if len(sys.argv)>6 else None]
ren=dz_render.decode(dzformat.unpack((S/'x157/p').read_bytes())[2]).to(dev)
seg=SegNet().eval(); seg.load_state_dict(load_file(segnet_sd_path)); seg=seg.to(dev)

def candidates(t,wrong,b,cm,g,first):
    seen,C=set(),[]
    def add(kind,ys,xs,v):
        key=(tuple(ys),tuple(xs),int(v[0]) if len(v)==1 else tuple(v))
        if key not in seen: seen.add(key); C.append((kind,np.array(ys),np.array(xs),np.array(v)))
    def classes(y,x): return set(t[max(y-1,0):y+2,max(x-1,0):x+2].ravel().tolist())-{int(t[y,x])}
    for y,x in zip(*np.nonzero(wrong)):
        for dy,dx in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            q,r=int(y+dy),int(x+dx)
            if 0<=q<H and 0<=r<W:
                for c in (classes(q,r)|{int(g[y,x])})-{int(t[q,r])}: add(0,[q],[r],[c])
    for y,x in zip(*np.nonzero(b>=80)):      # Q4 bits: 80 = 5 bits
        for c in classes(int(y),int(x)): add(1,[int(y)],[int(x)],[c])
    if not first:
        inn=(t!=cm)&(cm<5); lab,n=ndi.label(inn)
        for i,s in enumerate(ndi.find_objects(lab)):
            y,x=np.nonzero(lab[s]==i+1); y+=s[0].start; x+=s[1].start
            if 2<=len(y)<=24 and b[y,x].sum()>=96: add(2,y.tolist(),x.tolist(),cm[y,x].tolist())
    return C

rows,py,px,pv,done=[],[],[],[],[]; t0=time.time(); ev=0
with torch.inference_mode():
    for k in frames:
        if time.time()-t0>maxsec: break
        g=torch.from_numpy(np.array(G[k])).to(dev); t=torch.from_numpy(T[k].copy()).long()
        pred=lambda x:seg(ren(x.to(dev),None).clamp(0,255)).argmax(1)
        w0=(pred(t[None])[0]!=g); base=int(w0.sum()); C=candidates(T[k],w0.cpu().numpy(),np.array(B[k]),np.array(CM[k]),np.array(G[k]),k==0)
        for s in range(0,len(C),BS):
            x=t[None].repeat(len(C[s:s+BS]),1,1)
            for i,(_,y,xx,v) in enumerate(C[s:s+BS]): x[i,y,xx]=torch.from_numpy(v).long()
            for c,w in zip(C[s:s+BS],(pred(x)!=g).flatten(1).sum(1).tolist()):
                rows.append((k,c[0],len(c[1]),w-base,int(B[k][c[1],c[2]].sum()))); py.append(c[1]); px.append(c[2]); pv.append(c[3])
        ev+=len(C); done.append((k,base)); print(f'frame {k} base {base} cands {len(C)} best {min(r[3] for r in rows if r[0]==k):+d} | {ev/(time.time()-t0):.2f} evals/s',flush=True)
np.savez_compressed(out,rows=np.array(rows),y=np.concatenate(py).astype(np.int16),x=np.concatenate(px).astype(np.int16),v=np.concatenate(pv).astype(np.uint8),done=np.array(done))
