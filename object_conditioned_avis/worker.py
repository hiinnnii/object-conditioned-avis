"""Persistent PE-AV inference process in the isolated Python environment."""
import sys
import os
import json
import traceback
import numpy as np
import torch
from pathlib import Path
from transformers import PeAudioVideoModel

protocol=sys.stdout
sys.stdout=sys.stderr
torch.set_num_threads(4)
checkpoint=Path(sys.argv[1])
# Model-loading progress belongs on stderr; stdout is the request protocol.
device=os.environ.get("PEAV_DEVICE","cuda")
dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32
full_model=PeAudioVideoModel.from_pretrained(str(checkpoint),local_files_only=True,
    dtype=dtype,attn_implementation="sdpa")
model=full_model.audio_model.audio_encoder
del full_model
import gc
gc.collect()
model.to(device).eval()
model.requires_grad_(False)
print("PEAV_RPC "+json.dumps(dict(ready=True,frozen=all(not p.requires_grad for p in model.parameters()))),file=protocol,flush=True)
for line in sys.stdin:
    request=json.loads(line)
    if request.get("close"):
        break
    try:
        batch=np.load(request["input"],allow_pickle=False)
        waves=batch["waves"]
        features=[]
        with torch.inference_mode():
            for start in range(0,len(waves),4):
                wave=torch.from_numpy(waves[start:start+4]).to(device,dtype=dtype)
                value=model(input_values=wave[:,None]).last_hidden_state[:,1:]
                features.append(value.float().cpu().numpy())
        np.save(request["output"],np.concatenate(features))
        print("PEAV_RPC "+json.dumps(dict(ok=True)),file=protocol,flush=True)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        print("PEAV_RPC "+json.dumps(dict(ok=False,error=str(error))),file=protocol,flush=True)
