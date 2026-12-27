"""Mask-weighted spatial pooling on SAMOT feature maps."""
import torch

def valid_fraction(image_hw,padded_hw,feature_hw,device):
    h,w=image_hw;ph,pw=padded_hw;fh,fw=feature_hw
    if not(0<h<=ph and 0<w<=pw):raise ValueError('Invalid image/padding extent')
    y=((h-torch.arange(fh,device=device)*ph/fh)/(ph/fh)).clamp(0,1)
    x=((w-torch.arange(fw,device=device)*pw/fw)/(pw/fw)).clamp(0,1)
    return y[:,None]*x[None]


@torch.no_grad()
def predicted_rois(features,masks,sizes,padded_hw):
    """Prediction-only pooling, shared by train and inference; excludes padding."""
    # features T,C,H,W; masks Q,T,H,W. No GT masks used for pooling.
    t,c,h,w=features.shape;q=masks.shape[0]
    if masks.shape!=(q,t,h,w) or len(sizes)!=t:raise ValueError('Pooling geometry mismatch')
    rois=features.new_empty(q,t,c);scenes=features.new_empty(t,c)
    for ti in range(t):
        valid=valid_fraction(sizes[ti],padded_hw,(h,w),features.device)
        f=features[ti].detach().float()
        scene=(f*valid).flatten(1).sum(1)/valid.sum().clamp_min(1e-6);scenes[ti]=scene
        for start in range(0,q,16):
            z=masks[start:start+16,ti].detach().float()
            weights=z.sigmoid()*(z>0)*valid
            mass=weights.flatten(1).sum(1)
            pooled=weights.flatten(1)@f.flatten(1).T/mass[:,None].clamp_min(1e-6)
            rois[start:start+16,ti]=torch.where(mass[:,None]>0,pooled,scene[None])
    return rois,scenes
