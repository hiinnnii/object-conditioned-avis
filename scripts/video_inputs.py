"""Prepare aligned PE-AV audio alongside the official SAMOT video input."""
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import wavfile


def write_aligned_audio(video, waveform_path):
    # Stream alignment and sample conventions follow SAMOT v1.0.1's video decoder.
    from samot.video import command

    source = str(Path(video).resolve(strict=True))
    probe = [command("ffprobe"), "-v", "error", "-show_streams", "-of", "json", source]
    streams = json.loads(subprocess.check_output(probe))["streams"]
    visual = next(stream for stream in streams if stream["codec_type"] == "video"
                  and not stream.get("disposition", {}).get("attached_pic"))
    audio = next((stream for stream in streams if stream["codec_type"] == "audio"), None)
    rate = 44100
    if audio is None:
        mono = np.zeros(0, dtype=np.float32)
    else:
        extract = [command("ffmpeg"), "-nostdin", "-v", "error", "-i", source,
                   "-map", f"0:{audio['index']}", "-ac", "2", "-ar", str(rate), "-f", "s32le", "pipe:1"]
        stereo = np.frombuffer(subprocess.check_output(extract), dtype="<i4").reshape(-1, 2)
        mono = (stereo & np.int32(-256)).mean(axis=1) / 2147483647.0
        offset = round((float(audio.get("start_time", 0)) - float(visual.get("start_time", 0))) * rate)
        mono = np.pad(mono, (offset, 0)) if offset > 0 else mono[-offset:]
    waveform_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(waveform_path), rate, mono.astype(np.float32))


def decode(video, directory, *, audio_weights, aligned_wave_path):
    from samot.video import decode as decode_samot

    sample = decode_samot(video, directory, audio_weights=audio_weights)
    write_aligned_audio(video, aligned_wave_path)
    return sample
