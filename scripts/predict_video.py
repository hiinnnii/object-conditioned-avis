"""Run the released activity head on a local video with embedded audio."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.dino_audio_tokens import pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=pipeline.ROOT / "checkpoints/object_conditioned_avis_step_1000.pt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    Predictor, _, _ = pipeline.native()
    from scripts.video_inputs import decode

    saved = pipeline.load_checkpoint(args.checkpoint)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        images = root / "JPEGImages/clip"
        images.mkdir(parents=True)
        record = decode(args.video, images,
                        audio_weights=pipeline.SAMOT / "checkpoints/vggish-10086976.pth",
                        aligned_wave_path=root / "WAVAudios/clip.wav")
        predictor = Predictor(pipeline.SAMOT / "checkpoints/samot_r50.pth")
        model = predictor.views.model
        _, controller = pipeline.install_saved(model, saved["config"])
        try:
            pipeline.restore_delta(model, saved["adapter"])
            pipeline.restore_buffers(model, saved["buffers"])
            model.eval()
            tracks = predictor(record)
        finally:
            controller.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(dict(width=record["width"], height=record["height"], categories=predictor.categories,
                       timestamps_seconds=list(range(record["length"])), tracks=tracks),
                  file, allow_nan=False)
    print(f"Wrote {len(tracks)} tracks to {args.output}")


if __name__ == "__main__":
    main()
