# DALI 1.52-exact reference (chroma upsampled bilinear, rounded half-even to u8, then BT.601 limited, round)
# official nets on the original video: SegNet argmax/runner-up/margin for odd frames, PoseNet pose per pair. usage: gt.py LAB
import os,sys,time,torch,numpy as np
from pathlib import Path
S=Path(sys.argv[1]).resolve(); R=Path(os.environ.get('COMMA_REPO',Path.home()/'Projects/comma_video_compression_challenge')); sys.path.insert(0,str(R))
import av,torch.nn.functional as F
from frame_utils import rgb_to_yuv6
from modules import DistortionNet,posenet_sd_path,segnet_sd_path
dev=torch.device(os.environ.get('LAB_DEVICE','mps')); dn=DistortionNet().eval(); dn.load_state_dicts(posenet_sd_path,segnet_sd_path,'cpu'); dn=dn.to(dev)
H,W=874,1164
def frames():
    for f in av.open(str(R/'videos/0.mkv')).decode(video=0):
        yield [torch.from_numpy(np.frombuffer(f.planes[p],np.uint8).reshape(h,-1)[:,:w].copy()) for p,h,w in ((0,H,W),(1,H//2,W//2),(2,H//2,W//2))]
def batches(n=16):
    buf=[]
    for f in frames():
        buf.append(f)
        if len(buf)==n: yield buf; buf=[]
    if buf: yield buf
def rgb(buf):
    y,u,v=(torch.stack([f[i] for f in buf])[:,None].to(dev).float() for i in range(3))
    u,v=(F.interpolate(c,size=(H,W),mode='bilinear',align_corners=False).round()-128 for c in (u,v))
    y=(y-16)*(255/219)
    return torch.cat([y+1.5960267848*v,y-0.39176228842*u-0.81296764538*v,y+2.0172321417*u],1).clamp(0,255).round()
am,se,mg,po=[],[],[],[]; t=time.time()
with torch.inference_mode():
    for b in batches():
        x=rgb(b).unflatten(0,(-1,2))
        v,i=dn.segnet(dn.segnet.preprocess_input(x)).topk(2,dim=1)
        am.append(i[:,0].to(torch.uint8).cpu()); se.append(i[:,1].to(torch.uint8).cpu()); mg.append((v[:,0]-v[:,1]).half().cpu())
        po.append(dn.posenet(dn.posenet.preprocess_input(x))['pose'][:,:6].cpu())
        if len(am)%15==0: print(len(am)*8,f'{time.time()-t:.0f}s',flush=True)
for n,a in (('gt',am),('gt2',se),('margin',mg),('gtpose',po)): a=torch.cat(a).numpy(); np.save(S/f'work/{n}.npy',a); print(n,a.shape,flush=True)
