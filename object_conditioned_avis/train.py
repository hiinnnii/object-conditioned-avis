"""Train the full object-conditioned head with the frozen SAMOT backbone."""
import argparse
import fcntl
import itertools
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .audio import validate_assets
from .common import (BASE_WEIGHTS, FORMAT, ROOT, SAMOT, atomic_save, cpu_state, digest,
                     install_saved, load_checkpoint, native, restore_buffers, restore_delta,
                     seed_all, source_hashes)
from .dino import weight_digest


class SeededMapper:
    """Preserve the original per-sample augmentation and clip sampling seeds."""

    def __init__(self, mapper, seed, offset):
        self.mapper = mapper
        self.seed = seed
        self.index = offset

    def __call__(self, record):
        state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        seed = (self.seed + self.index) % 2**32
        self.index += 1
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            return self.mapper(record)
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])


def build_loader(cfg, start):
    from avism import AVISDatasetMapper, build_detection_train_loader
    from avism.data.build import get_detection_dataset_dicts
    from detectron2.data.samplers import TrainingSampler

    offset = start * cfg.SOLVER.IMS_PER_BATCH
    dataset = get_detection_dataset_dicts("avis_train", filter_empty=cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS)
    if len(dataset) != 616:
        raise ValueError("Expected 616 AVISeg training videos.")

    class OffsetSampler(TrainingSampler):
        def __iter__(self):
            return itertools.islice(super().__iter__(), offset, None)

    return build_detection_train_loader(
        cfg, mapper=SeededMapper(AVISDatasetMapper(cfg, is_train=True), cfg.SEED, offset),
        dataset=dataset, dataset_name="avis_train", sampler=OffsetSampler(len(dataset), seed=cfg.SEED))


def build_training_config(args):
    _, model_config, _ = native()
    cfg = model_config(SAMOT / "configs/train_r50.yaml")
    cfg["eval_only"] = False
    cfg.SEED = args.seed
    cfg.MODEL.WEIGHTS = str(BASE_WEIGHTS)
    cfg.SOLVER.IMS_PER_BATCH = args.batch
    cfg.SOLVER.MAX_ITER = args.schedule_steps
    cfg.SOLVER.BASE_LR = args.lr
    cfg.SOLVER.STEPS = (3200,) if args.schedule_steps > 3200 else ()
    cfg.SOLVER.WARMUP_ITERS = min(cfg.SOLVER.WARMUP_ITERS, args.schedule_steps)
    cfg.SOLVER.AMP.ENABLED = False
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 1.
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.DATALOADER.ASPECT_RATIO_GROUPING = False
    cfg.DATASETS.TRAIN = ("avis_train",)
    cfg.DATASETS.TEST = ()
    cfg.OUTPUT_DIR = str(args.output)
    cfg.freeze()
    return cfg


def save_checkpoint(path, model, spec, step, training_state=None):
    state = dict(format=FORMAT, config=spec, step=step,
                 adapter=cpu_state(model.activity_head.named_parameters()),
                 buffers=cpu_state(model.named_buffers()))
    state["adapter"] = {"activity_head." + name: value for name, value in state["adapter"].items()}
    if training_state is not None:
        state.update(training_state)
    atomic_save(path, state)


def train(args):
    out = args.output
    last = out / "last.pt"
    if args.resume:
        saved = load_checkpoint(last, inference=False)
    else:
        if any(path.name != ".train.lock" for path in out.iterdir()):
            raise FileExistsError("Use an empty output directory or pass --resume.")
        saved = None

    spec = dict(options=dict(batch=args.batch, lr=args.lr, seed=args.seed, hidden=64,
                             schedule_steps=args.schedule_steps),
                source_hashes=source_hashes(), samot_sha256=digest(BASE_WEIGHTS),
                dino_weights_sha256=weight_digest(), peav_audio=validate_assets(),
                train_annotation_sha256=digest(ROOT / "avio/datasets/train.json"))
    if saved is not None and saved["config"] != spec:
        raise ValueError("Resume hyperparameters, assets or dataset differ.")

    seed_all(args.seed)
    cfg = build_training_config(args)
    from detectron2.modeling import build_model
    from samot.trainer_base import Trainer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = build_model(cfg)
    model.load_state_dict(torch.load(BASE_WEIGHTS, map_location="cpu", weights_only=True)["model"])
    _, controller = install_saved(model, spec)
    try:
        model.eval()
        model.activity_head.train()
        optimizer = Trainer.build_optimizer(cfg, model)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        scheduler = Trainer.build_lr_scheduler(cfg, optimizer)
        start = 0
        if saved is not None:
            restore_delta(model, saved["adapter"])
            restore_buffers(model, saved["buffers"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            start = saved["step"]
        if start > args.steps:
            raise ValueError("--steps precedes the saved checkpoint.")
        batches = iter(build_loader(cfg, start))
        history = out / "history.jsonl"
        rows = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
        history.write_text("".join(json.dumps(row) + "\n" for row in rows if row["step"] <= start))
        (out / "config.json").write_text(json.dumps(spec, indent=2) + "\n")
        with history.open("a") as file:
            for step in range(start, args.steps):
                begin = time.monotonic()
                seed_all(args.seed + step)
                batch = next(batches)
                optimizer.zero_grad(set_to_none=True)
                losses = controller.training_loss(batch)
                total = sum(losses.values())
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Nonfinite loss at update {step + 1}")
                total.backward()
                for p in model.activity_head.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        raise FloatingPointError(f"Nonfinite gradient at update {step + 1}")
                optimizer.step()
                scheduler.step()
                update = step + 1
                row = dict(step=update, seconds=time.monotonic() - begin,
                           lr=optimizer.param_groups[0]["lr"],
                           losses={name: float(loss.detach()) for name, loss in losses.items()},
                           **controller.last_stats)
                file.write(json.dumps(row, allow_nan=False) + "\n")
                file.flush()
                if update % 20 == 0 or step == start:
                    print(json.dumps(row), flush=True)
                if update % args.checkpoint_period == 0 or update == args.steps:
                    save_checkpoint(last, model, spec, update,
                                    dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()))
        save_checkpoint(out / "final.pt", model, spec, args.steps)
        print(f"Saved {out / 'final.pt'}")
    finally:
        controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--schedule-steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-period", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.steps <= args.schedule_steps or min(args.batch, args.lr, args.checkpoint_period) <= 0:
        parser.error("Use positive settings and --steps no larger than --schedule-steps.")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".train.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
