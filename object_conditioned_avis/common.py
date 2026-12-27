"""External SAMOT setup and checkpoint I/O shared by training and inference."""
import hashlib
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SAMOT = ROOT / "SAMOT"
FORMAT = "object_conditioned_avis_v1"
BASE_WEIGHTS = SAMOT / "checkpoints/samot_r50.pth"


def native():
    os.environ["SAMOT_DATASETS"] = str(ROOT / "avio/datasets")
    if str(SAMOT) not in sys.path:
        sys.path.insert(0, str(SAMOT))
    from samot.predictor import Predictor, model_config
    from detectron2.data import DatasetCatalog
    return Predictor, model_config, DatasetCatalog


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def source_hashes():
    return {str(path.relative_to(ROOT)): digest(path)
            for path in Path(__file__).parent.glob("*.py")}


def cpu_state(values):
    return {name: value.detach().cpu().clone() for name, value in values}


def atomic_save(path, state):
    with NamedTemporaryFile(dir=path.parent, suffix=".pt.tmp", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_checkpoint(path, *, inference):
    saved = torch.load(path, map_location="cpu", weights_only=inference)
    if saved.get("format") != FORMAT:
        raise ValueError("Expected an Object-Conditioned AVIS checkpoint.")
    spec = saved["config"]
    if spec["samot_sha256"] != digest(BASE_WEIGHTS):
        raise ValueError("The SAMOT checkpoint differs from the one used to train the head.")
    if spec["source_hashes"] != source_hashes():
        raise ValueError("The implementation differs from the one recorded in this checkpoint.")
    return saved


def install_saved(model, spec):
    from .runtime import install
    options = spec["options"]
    return install(model, hidden=options["hidden"], seed=options["seed"],
                   weights_sha=spec["dino_weights_sha256"])


def restore_delta(model, values):
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    restore_tensors(params, values)


def restore_buffers(model, values):
    restore_tensors(dict(model.named_buffers()), values)


@torch.no_grad()
def restore_tensors(destination, source):
    if destination.keys() != source.keys():
        raise ValueError("Checkpoint tensor names differ from the installed model.")
    for name, value in source.items():
        if value.shape != destination[name].shape:
            raise ValueError(f"Checkpoint tensor has the wrong shape: {name}")
        destination[name].copy_(value)
