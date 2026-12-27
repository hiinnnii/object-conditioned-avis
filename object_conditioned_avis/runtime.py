import ast
import inspect
import textwrap
import types
import random
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .losses import real_hard_negative_loss
from .dino import FrozenDino, PatchAttention, local_patch_mask
from .audio import AudioTokenClient, ObjectAudioAttention
from .roi import predicted_rois
from .common import ROOT, SAMOT

class ActivityHead(nn.Module):
    def __init__(self, hidden=64, class_dimension=16):
        super().__init__()
        if hidden % 4:
            raise ValueError("Hidden dimension must be divisible by four")
        self.input = nn.Linear(640, hidden)
        self.patch_attention = PatchAttention(hidden)
        self.object_norm = nn.LayerNorm(hidden)
        self.object_attention = nn.MultiheadAttention(hidden, 4, dropout=0., batch_first=True)
        self.time_norm = nn.LayerNorm(hidden)
        self.time_attention = nn.MultiheadAttention(hidden, 4, dropout=0., batch_first=True)
        self.relative_time = nn.Linear(1, hidden, bias=False)
        self.output = nn.Linear(hidden, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        # Keep common DINO-head initialization identical for the same seed.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            self.audio_attention=ObjectAudioAttention(hidden)

    def forward(self, embedding, roi, audio, times=None, patches=None, allowed=None, audio_tokens=None):
        queries, frames, _ = roi.shape
        if queries == 0:
            return roi.new_zeros((0, frames))
        if times is None:
            times = torch.arange(frames, device=roi.device, dtype=roi.dtype)
        times = torch.as_tensor(times, device=roi.device, dtype=roi.dtype)
        query = F.layer_norm(embedding, (256,))[:, None].expand(queries, frames, 256)
        visual = F.layer_norm(roi, (256,))
        acoustic = F.layer_norm(audio, (128,))[None].expand(queries, frames, 128)
        value = F.gelu(self.input(torch.cat((query, visual, acoustic), -1)))
        if patches is None or allowed is None:
            raise ValueError("DINO patches and prediction-derived patch mask required")
        visual=self.patch_attention(embedding,audio,patches,allowed)
        if audio_tokens is None:
            raise ValueError("Unpooled PE-AV audio tokens required")
        value=value+visual+self.audio_attention(visual,audio_tokens)
        # Spatial comparison treats frames as independent batch elements.
        spatial = self.object_norm(value.transpose(0, 1))
        value = value + self.object_attention(spatial, spatial, spatial, need_weights=False)[0].transpose(0, 1)
        # Original sampled timestamps determine neighborhoods and relative position.
        offset = (times - times[0])[:, None] / 4.
        temporal = self.time_norm(value + self.relative_time(offset)[None])
        equal = times[:, None] == times[None, :]
        duplicate = (equal & torch.ones_like(equal).tril(-1)).any(-1)
        blocked = (times[:, None] - times[None, :]).abs() > 4
        blocked = blocked | duplicate[None]
        value = value + self.time_attention(temporal, temporal, temporal, attn_mask=blocked, need_weights=False)[0]
        return 12 * (self.output(value).squeeze(-1) / 12).tanh()


def preservation_loss(raw, adjusted, target):
    foreground = target > .5
    if not foreground.any():
        return adjusted.sum() * 0.
    # Penalize lost foreground confidence directly, normalized by foreground area.
    probability_loss = F.relu(raw.detach().sigmoid() - adjusted.sigmoid())
    return probability_loss[foreground].mean()


def patch(original):
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    function=tree.body[0];function.decorator_list=[]
    # Native inference deletes its input dictionary before mask interpolation.
    function.body.insert(0, ast.parse("_activity_frame_times = batched_inputs['frame_idx']").body[0])
    function.body.insert(0, ast.parse("_activity_images = batched_inputs['image']").body[0])
    function.body.insert(0, ast.parse("_audio_token_sample = batched_inputs").body[0])

    class Insert(ast.NodeTransformer):
        count=0
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='_roi_consume':
                self.count+=1
                extra=ast.parse("mask_pred = self._activity_adjust(mask_embed, m_f, mask_pred, audio_features, _roi_image_sizes, _roi_padded_sizes, i*self.test_interpolate_chunk_size, _activity_frame_times, _activity_images, _audio_token_sample)").body[0]
                return [extra,node]
            return node
    change=Insert();tree=change.visit(tree)
    if change.count!=1:raise RuntimeError('Native mask hook changed')
    ast.fix_missing_locations(tree)
    namespace=dict(original.__func__.__globals__)
    exec(compile(tree,'<counterfactual_activity>','exec'),namespace)
    return namespace[function.name]

@torch.no_grad()
def extract(model,sample):
    from detectron2.structures import ImageList
    images=ImageList.from_tensors([(im.to(model.device)-model.pixel_mean)/model.pixel_std for im in sample['image']],model.size_divisibility)
    audio=torch.as_tensor(np.asarray(sample['audio']),device=model.device,dtype=torch.float32)
    for adapter in model.sem_seg_head.predictor.adapter:adapter._previous_context={}
    queries=[];features=[];audios=[]
    for start in range(0,len(audio),model.test_run_chunk_size):
        end=start+model.test_run_chunk_size
        _,query,feature,ac=model.sem_seg_head(model.backbone(images.tensor[start:end]),audio[start:end])
        queries.append(query[-1]);features.append(model.vita_module.vita_mask_features(feature));audios.append(ac)
    features=torch.cat(features)
    output,_=model.vita_module(torch.cat(queries)[None],torch.cat(audios))
    patches=model.dino_encoder(sample["image"])
    allowed=local_patch_mask(torch.einsum('qc,tchw->qthw',output['pred_mask_embed'][-1,0],features),
                             images.image_sizes,[images.tensor.shape[-2:]]*len(audio))
    class_scores=output['pred_logits'][-1,0].softmax(-1)[:, :-1]
    flat=class_scores.flatten().topk(model.test_topk_per_image,sorted=False).indices
    slots=torch.div(flat,class_scores.shape[-1],rounding_mode='floor')
    embedding=output['pred_mask_embed'][-1,0][slots]
    masks=torch.einsum('qc,tchw->qthw',embedding,features)
    roi,_=predicted_rois(features,masks,images.image_sizes,images.tensor.shape[-2:])
    if 'activity_masks' in sample:
        targets=sample['activity_masks'].to(model.device)
        padded=targets.new_zeros((len(targets),len(audio),*images.tensor.shape[-2:]))
        padded[:,:,:targets.shape[-2],:targets.shape[-1]]=targets
        labels=sample['activity_labels'].to(model.device)
    else:
        _,target=model.prepare_targets([sample],images)
        padded=target[0]['masks'].float()
        labels=target[0]['labels']
    target=F.interpolate(padded,size=masks.shape[-2:],mode='nearest')
    pred=(masks>0).float().flatten(1);gt=target.flatten(1)
    union=pred.sum(1)[:,None]+gt.sum(1)[None] - pred@gt.T
    overlaps=pred@gt.T/union.clamp_min(1)
    probability=class_scores[slots][:,labels]
    qi,gi=linear_sum_assignment((-overlaps-.25*probability).cpu().numpy())
    return embedding,roi,audio,masks,target[gi],torch.as_tensor(gi,device=model.device),torch.as_tensor(qi,device=model.device),overlaps[qi,gi],dict(dino_patches=patches,dino_allowed=allowed[slots],candidate_labels=flat % class_scores.shape[-1],class_probability=class_scores.flatten()[flat],targets=target,gt_labels=labels)

class PairBank:
    def __init__(self):
        data=json.loads((ROOT/'avio/datasets/train.json').read_text())
        by_video={}
        for a in data['annotations']:by_video.setdefault(a['video_id'],[]).append(a)
        self.pool=[]
        for v in data['videos']:
            anns=by_video.get(v['id'],[])
            for start in range(0,v['length']-5,6):
                seq=[[a for a in anns if a['segmentations'][t]] for t in range(start,start+6)]
                if all(len(x)==1 and x[0]['id']==seq[0][0]['id'] for x in seq):
                    self.pool.append((v,start,seq[0][0]))
        if len(set(x[2]['category_id'] for x in self.pool))<2:raise ValueError('Need distinct source categories')

    def sample(self):
        import cv2
        from scipy.io import wavfile
        from scipy.signal import resample_poly
        from pycocotools import mask as mu
        from samot.audio import encode_audio
        first=random.choice(self.pool)
        same_class = random.random() < .5
        candidates=[x for x in self.pool if x[0]['id']!=first[0]['id'] and
                    (x[2]['category_id']==first[2]['category_id'])==same_class]
        if not candidates:
            candidates=[x for x in self.pool if x[0]['id']!=first[0]['id']]
        second=random.choice(candidates)
        self.last_same_class=second[2]['category_id']==first[2]['category_id']
        images=[];masks=[];waves=[];labels=[]
        for video,start,ann in (first,second):
            root=ROOT/'avio/datasets/train'
            key=Path(video['file_names'][start]).parent.name
            rate,wave=wavfile.read(str(root/'WAVAudios'/(key+'.wav')))
            wave=wave[start*rate:(start+6)*rate].astype(np.float64)
            if wave.ndim==2:wave=wave.mean(1)
            wave=resample_poly(wave,16000//math.gcd(rate,16000),rate//math.gcd(rate,16000))
            wave=np.pad(wave,(0,max(0,96000-len(wave))))[:96000]
            wave/=max(float(np.sqrt(np.mean(wave**2))),1e-8);waves.append(wave)
            ims=[];ms=[]
            for t in range(start,start+6):
                image=cv2.imread(str(root/'JPEGImages'/video['file_names'][t]))
                if image is None:raise FileNotFoundError(video['file_names'][t])
                seg=ann['segmentations'][t]
                mask=mu.decode(mu.merge(mu.frPyObjects(seg,video['height'],video['width']))) if isinstance(seg,list) else mu.decode(seg)
                ims.append(cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(384,256)))
                ms.append(cv2.resize(mask,(384,256),interpolation=cv2.INTER_NEAREST))
            images.append(ims);masks.append(np.stack(ms));labels.append(ann['category_id']-1)
        canvas=np.concatenate(images,axis=2)
        targets=np.zeros((2,6,256,768),np.float32)
        targets[0,:,:,:384]=masks[0];targets[1,:,:,384:]=masks[1]
        if random.random()<.5:canvas=canvas[:,:,::-1].copy();targets=targets[:,:,:,::-1].copy()
        a,b=waves;scale=.9/max(abs(a).max(),abs(b).max(),abs(a+b).max(),1e-8)
        feats=encode_audio(np.concatenate([a,b,a+b])*scale,16000,18,SAMOT/'checkpoints/vggish-10086976.pth').reshape(3,6,128)
        return [dict(image=[torch.from_numpy(x.transpose(2,0,1).copy()) for x in canvas],audio=feats[k],peav_wave=([a,b,a+b][k]*scale).astype(np.float32),activity_masks=torch.from_numpy(targets),activity_labels=torch.tensor(labels),frame_idx=list(range(6))) for k in range(3)]

class Controller:
    def __init__(self,model,seed):
        self.model=model;self.seed=seed;self.bank=None;self.last_stats={}
        self.audio_tokens=AudioTokenClient()
        self.original=model.inference
        model._activity_adjust=self.adjust
        model.inference=types.MethodType(patch(self.original),model)

    def adjust(self,embedding,features,masks,audio,sizes,pads,start,times,images,sample):
        length=features.shape[0]
        roi,_=predicted_rois(features,masks,sizes[start:start+length],pads[start])
        patches=self.model.dino_encoder(images[start:start+length])
        allowed=local_patch_mask(masks,sizes[start:start+length],pads[start:start+length])
        tokens=self.audio_tokens.fetch(sample,start,length).to(self.model.device)
        delta=self.model.activity_head(embedding,roi,audio[start:start+length],
            times[start:start+length],patches,allowed,tokens)
        return masks+delta[:,:,None,None]

    def training_loss(self,batch):
        terms=[];comparisons=[];stats=[];preservation=[];pair_types=[];real_losses={};negative_stats=dict(hard_negative_frames=0,hard_negative_candidates=0)
        synthetic=(torch.initial_seed()-self.seed)%2==1
        if synthetic and self.bank is None:self.bank=PairBank()
        for sample in batch:
            conditions=self.bank.sample() if synthetic else [sample]
            deltas=[];reliable=[]
            if synthetic:pair_types.append(self.bank.last_same_class)
            for k,item in enumerate(conditions):
                embedding,roi,audio,all_masks,target,ids,qi,quality,metadata=extract(self.model,item)
                if len(ids)==0:
                    terms.append(self.model.activity_head.output.weight.sum()*0)
                    continue
                tokens=self.audio_tokens.fetch(item).to(self.model.device)
                all_delta=self.model.activity_head(embedding,roi,audio,item["frame_idx"],metadata["dino_patches"],metadata["dino_allowed"],tokens)
                if not synthetic:
                    extra,counts=real_hard_negative_loss(all_delta,all_masks,
                        metadata["candidate_labels"],metadata["class_probability"],
                        metadata["targets"],metadata["gt_labels"],(qi,ids))
                    for name,value in extra.items():
                        real_losses.setdefault(name,[]).append(value)
                    for name,value in counts.items():
                        negative_stats[name]+=value
                delta=all_delta[qi]
                masks=all_masks[qi]
                active=torch.ones(len(ids),device=masks.device,dtype=torch.bool)
                if synthetic and k<2:active=ids==k
                desired=target*active[:,None,None,None]
                preservation.append(preservation_loss(masks, masks+delta[:,:,None,None], desired))
                # The same point positions supervise on/off conditions.
                flat=(masks+delta[:,:,None,None]).flatten(2)
                truth=desired.flatten(2)
                ix=torch.linspace(0,flat.shape[-1]-1,min(2048,flat.shape[-1]),device=masks.device).long()
                bce=F.binary_cross_entropy_with_logits(flat[:,:,ix],truth[:,:,ix],reduction='none').mean((1,2))
                prob=flat[:,:,ix].sigmoid();gt=truth[:,:,ix]
                dice=1-(2*(prob*gt).sum((1,2))+1)/(prob.sum((1,2))+gt.sum((1,2))+1)
                # Equal known-positive/known-negative object weight. Real unmatched queries are ignored.
                loss=bce+dice
                groups=[loss[active].mean()] if active.any() else []
                if (~active).any():groups.append(loss[~active].mean())
                terms.append(torch.stack(groups).mean())
                ordered=delta.new_zeros(len(ids),delta.shape[1]).index_copy(0,ids,delta)
                deltas.append(ordered)
                reliable.append(quality.new_zeros(len(ids)).index_copy(0,ids,quality)>=.3)
                stats.append(float(delta.detach().mean()))
            if synthetic and len(deltas)==3 and torch.stack(reliable).all():
                # Removing source A/B must lower its own correction while retaining the other.
                comparisons.extend([F.relu(1+deltas[1][0]-deltas[0][0]).mean(),
                                    F.relu(1+deltas[0][1]-deltas[1][1]).mean(),
                                    (deltas[2][0]-deltas[0][0]).square().mean(),
                                    (deltas[2][1]-deltas[1][1]).square().mean()])
        self.last_stats=dict(synthetic=synthetic,delta_mean=float(np.mean(stats)) if stats else 0.,same_class_pairs=sum(pair_types),synthetic_pairs=len(pair_types))
        self.last_stats.update(negative_stats)
        losses=dict(loss_preservation=2*torch.stack(preservation).mean() if preservation else terms[0]*0, loss_activity=torch.stack(terms).mean(),loss_switch=.1*torch.stack(comparisons).mean() if comparisons else terms[0]*0)
        losses.update({key:torch.stack(values).mean() for key,values in real_losses.items()})
        return losses

    def close(self):
        self.audio_tokens.close()
        self.model.inference=self.original
        delattr(self.model,'_activity_adjust')

def install(model,hidden=64,class_dimension=16,seed=42,weights_sha=None,**unused):
    model.requires_grad_(False)
    model.dino_encoder=FrozenDino(weights_sha).to(model.device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model.activity_head=ActivityHead(hidden).to(model.device)
    return dict(trainable_parameters=sum(p.numel() for p in model.activity_head.parameters()),official_baseline=True),Controller(model,seed)
