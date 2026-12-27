"""Frozen PE-AV features, original WAV alignment, and trainable attention."""
import json
import os
import subprocess
import tempfile
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from .common import ROOT

CHECKPOINT=ROOT/"runtime/peav_hub/models--facebook--pe-av-base/snapshots/1c4c329b78d80a18d860ebfb05daebff4bc44518"
PYTHON=ROOT/".peav_env/bin/python"
WEIGHT_SHA="c87718fb93e00f3b2e5c886b3a6a589ee3bc3d29ea0c1a2e1f6b1e141c19170e"

def validate_assets():
    path=CHECKPOINT/"model.safetensors"
    if not path.is_file() or path.stat().st_size!=4134930120:
        raise FileNotFoundError("Complete official PE-AV Base weights required: "+str(path))
    if not PYTHON.is_file():
        raise FileNotFoundError("PE-AV Python environment missing: "+str(PYTHON))
    return dict(repo="facebook/pe-av-base",revision=CHECKPOINT.name,
                weights_size=path.stat().st_size,expected_sha256=WEIGHT_SHA,
                features="frozen PE-AV audio encoder last_hidden_state without CLS; one-second original WAV",
                python=str(PYTHON.relative_to(ROOT)))

class AudioTokenClient:
    def __init__(self):
        validate_assets()
        directory=ROOT/"runtime/audio_token_ipc";directory.mkdir(parents=True,exist_ok=True)
        self.directory=Path(tempfile.mkdtemp(prefix="worker_",dir=str(directory)))
        self.log=(self.directory/"worker.log").open("w")
        env=os.environ.copy()
        # The SAMOT CUDA-library override is incompatible with the worker Torch.
        env.pop("LD_LIBRARY_PATH",None)
        env.pop("PYTHONPATH",None)
        self.process=subprocess.Popen([str(PYTHON),"-u",str(Path(__file__).with_name("worker.py")),str(CHECKPOINT)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,env=env)
        self.waves=OrderedDict()
        ready=self._response("ready")
        if not ready.get("frozen"):
            self.close()
            raise RuntimeError("PE-AV encoder must be frozen")

    def _response(self,key):
        while True:
            line=self.process.stdout.readline()
            if not line:
                raise RuntimeError("PE-AV worker stopped. See "+str(self.directory/"worker.log"))
            if line.startswith("PEAV_RPC "):
                result=json.loads(line[len("PEAV_RPC "):])
                break
            self.log.write(line)
            self.log.flush()
        if not result.get(key):
            raise RuntimeError("PE-AV error: "+str(result)+"; log "+str(self.directory/"worker.log"))
        return result

    def _wave(self,path):
        path=str(path)
        if path not in self.waves:
            rate,data=wavfile.read(path)
            scale=float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype,np.integer) else 1.
            data=data.astype(np.float32)/scale
            if data.ndim==2:data=data.mean(1)
            self.waves[path]=(rate,data)
            if len(self.waves)>4:self.waves.popitem(last=False)
        return self.waves[path]

    def fetch(self,sample,start=0,length=None):
        if length is None:length=len(sample["image"])-start
        waves=[]
        if "peav_wave" not in sample:
            frame=Path(sample["file_names"][0])
            wave_path=frame.parents[2]/"WAVAudios"/(frame.parent.name+".wav")
            rate,wave=self._wave(wave_path)
        for index in range(start,start+length):
            if "peav_wave" in sample:
                rate=16000;wave=sample["peav_wave"]
            timestamp=int(sample["frame_idx"][index])
            segment=wave[timestamp*rate:(timestamp+1)*rate]
            segment=np.pad(segment,(0,max(0,rate-len(segment))))[:rate]
            if rate!=48000:
                import math
                segment=resample_poly(segment,48000//math.gcd(rate,48000),rate//math.gcd(rate,48000))
            waves.append(np.asarray(segment[:48000],dtype=np.float32))
        inp=self.directory/"input.npz";output=self.directory/"output.npy"
        np.savez(inp,waves=np.stack(waves))
        self.process.stdin.write(json.dumps(dict(input=str(inp),output=str(output)))+"\n")
        self.process.stdin.flush();self._response("ok")
        value=torch.from_numpy(np.load(output,allow_pickle=False).copy())
        inp.unlink();output.unlink()
        if value.ndim!=3 or value.shape[0]!=length or value.shape[-1]!=1024 or value.shape[1]<1 or not torch.isfinite(value).all():
            raise ValueError("Unexpected PE-AV feature layout")
        return value

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"close":true}\n');self.process.stdin.flush()
            except BrokenPipeError:
                pass
            try:self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait()
        self.log.close()

class ObjectAudioAttention(nn.Module):
    def __init__(self,hidden=64):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,hidden))
        self.key=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,hidden))
        self.attention=nn.MultiheadAttention(hidden,4,dropout=0.,batch_first=True)
        self.fusion=nn.Sequential(nn.LayerNorm(hidden*4),nn.Linear(hidden*4,hidden),nn.GELU())

    def forward(self,visual,audio_tokens):
        queries,frames,hidden=visual.shape
        tokens=audio_tokens.shape[1]
        q=self.query(visual).reshape(queries*frames,1,hidden)
        keys=self.key(audio_tokens)[None].expand(queries,-1,-1,-1).reshape(queries*frames,tokens,hidden)
        evidence=self.attention(q,keys,keys,need_weights=False)[0][:,0].reshape(queries,frames,hidden)
        return self.fusion(torch.cat((visual,evidence,visual*evidence,(visual-evidence).abs()),-1))
