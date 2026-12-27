"""Frozen DINOv3 ViT-S/16 and mask-aligned local patch attention."""
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .common import ROOT

WEIGHTS = ROOT / "runtime/dino_hub/models--timm--vit_small_patch16_dinov3.lvd1689m/snapshots/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors"

def weight_digest():
    if not WEIGHTS.is_file():
        raise FileNotFoundError("DINOv3 weights missing: " + str(WEIGHTS))
    h = hashlib.sha256()
    with WEIGHTS.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

class FrozenDino(nn.Module):
    def __init__(self, expected_sha=None):
        super().__init__()
        import timm
        from safetensors.torch import load_file
        actual = weight_digest()
        if expected_sha is not None and actual != expected_sha:
            raise ValueError("DINO weight fingerprint changed")
        self.encoder = timm.create_model("vit_small_patch16_dinov3", pretrained=False,
                                        img_size=(256,384), num_classes=0)
        self.encoder.load_state_dict(load_file(str(WEIGHTS)), strict=True)
        self.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std", torch.tensor([.229,.224,.225])[None,:,None,None])

    @torch.no_grad()
    def forward(self, images):
        self.eval()
        outputs=[]
        device=self.mean.device
        for start in range(0,len(images),4):
            batch=torch.stack([F.interpolate(im[None].to(device).float()/255.,
                size=(256,384),mode="bicubic",align_corners=False).squeeze(0)
                for im in images[start:start+4]])
            batch=(batch-self.mean)/self.std
            features=self.encoder.forward_features(batch)
            outputs.append(features[:,self.encoder.num_prefix_tokens:])
        return torch.cat(outputs) # T,16*24,384; excludes class/register tokens.

def local_patch_mask(masks, sizes, pads):
    queries,frames,_,_=masks.shape
    allowed=[]
    y=(torch.arange(16,device=masks.device)+.5)/16
    x=(torch.arange(24,device=masks.device)+.5)/24
    yy,xx=torch.meshgrid(y,x,indexing="ij")
    for t,(size,pad) in enumerate(zip(sizes,pads)):
        h,w=size;ph,pw=pad
        grid=torch.stack((2*xx*w/pw-1,2*yy*h/ph-1),-1)[None].expand(queries,-1,-1,-1)
        values=F.grid_sample(masks[:,t,None].float(),grid,align_corners=False)
        local=F.max_pool2d((values>0).float(),3,stride=1,padding=1)[:,0].bool()
        allowed.append(local.flatten(1))
    return torch.stack(allowed,1) # Q,T,384; geometry uses unpadded image extent.

class PatchAttention(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(256+128),nn.Linear(256+128,hidden))
        self.keys=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,hidden))
        self.attention=nn.MultiheadAttention(hidden,4,dropout=0.,batch_first=True)
        self.output=nn.Linear(hidden,hidden)

    def forward(self, embedding,audio,patches,allowed):
        queries,frames,tokens=allowed.shape
        query=self.query(torch.cat((embedding[:,None].expand(-1,frames,-1),
                                    audio[None].expand(queries,-1,-1)),-1)).reshape(queries*frames,1,-1)
        keys=self.keys(patches).unsqueeze(0).expand(queries,-1,-1,-1).reshape(queries*frames,tokens,-1)
        padding=~allowed.reshape(queries*frames,tokens)
        valid=(~padding).any(-1)
        # Avoid all-masked attention NaNs; empty masks receive zero residual.
        padding=padding & valid[:,None]
        result=self.attention(query,keys,keys,key_padding_mask=padding,need_weights=False)[0]
        return self.output(result[:,0]).reshape(queries,frames,-1)*valid.reshape(queries,frames,1)
