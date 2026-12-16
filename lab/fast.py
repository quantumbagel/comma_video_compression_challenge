# tokens.u8 -> render (#157 renderer+knobs) -> official SegNet/PoseNet distortion. FAST variant: skips full-res dithering, feeds the 384x512 targets straight to the nets. usage: fast.py LAB tokens out.npz [device] [nframes]
import os,sys,time,math,torch,numpy as np
from pathlib import Path
import torch.nn.functional as F
S=Path(sys.argv[1]).resolve(); R=Path(os.environ.get('COMMA_REPO',Path.home()/'Projects/comma_video_compression_challenge'))
sys.path[:0]=[str(S/'p157/submissions/darskkaa_dz'),str(R)]
import dz_render,dz_motion,dz_dither,dzformat
from frame_utils import rgb_to_yuv6
from modules import DistortionNet,posenet_sd_path,segnet_sd_path
_gs=F.grid_sample
def gs(a,g,mode='bilinear',padding_mode='border',align_corners=False):  # MPS lacks border padding: clamp coords to pixel centres instead
    h,w=a.shape[-2:]; lim=torch.tensor([1-1/w,1-1/h],device=g.device)
    return _gs(a,torch.minimum(torch.maximum(g,-lim),lim),mode=mode,padding_mode='zeros',align_corners=align_corners)
dev=torch.device(os.environ.get('LAB_DEVICE','mps'))
if dev.type=='mps': F.grid_sample=gs
tok=torch.from_numpy(np.fromfile(sys.argv[2],np.uint8).reshape(-1,384,512).copy()); N=len(tok)
_,_,sem,car,_,_=dzformat.unpack((S/'x157/p').read_bytes())
net=dz_render.decode(sem).to(dev); knobs=torch.from_numpy(dz_motion.decode_blob(car)).to(dev); POSE='nopose' not in sys.argv
dn=DistortionNet().eval(); dn.load_state_dicts(posenet_sd_path,segnet_sd_path,'cpu'); dn=dn.to(dev)
seg=np.load(S/'work/gt.npy',mmap_mode='r'); gpose=torch.from_numpy(np.load(S/'work/gtpose.npy')).to(dev); sd,pd,wrong=[],[],[]; t0=time.time()
with torch.inference_mode():
    for s in range(0,N,8):
        e=min(s+8,N); t=tok[s:e].long().to(dev)
        m=net(t,torch.arange(s,e,device=dev)).clamp(0,255)
        w=dn.segnet(m).argmax(1).cpu().numpy()!=seg[s:e]
        if POSE:
            sl=dz_motion.slave(m,t,knobs[s:e]).clamp(0,255)
            yuv=rgb_to_yuv6(torch.stack([sl,m],1).flatten(0,1)).unflatten(0,(e-s,2)).flatten(1,2)
            po=dn.posenet(yuv)['pose'][:,:6]
        else: po=gpose[s:e]
        wrong.append(np.packbits(w,axis=-1)); sd.append(w.mean((1,2))); pd.append((po-gpose[s:e]).pow(2).mean(1).cpu().numpy())
        if s%120==0: print(s,f'{time.time()-t0:.0f}s seg {np.concatenate(sd).mean():.8f} pose {np.concatenate(pd).mean():.3e}',flush=True)
sd,pd=np.concatenate(sd),np.concatenate(pd); np.savez(sys.argv[3],seg=sd,pose=pd,wrong=np.concatenate(wrong))
print(f'N={N} SEG {sd.mean():.8f} POSE {pd.mean():.4e} TERMS {100*sd.mean()+math.sqrt(10*pd.mean()):.6f}')
