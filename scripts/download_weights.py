"""Fetch pinned upstream weights into the paths used by training and inference."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com"


def check(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}. Move the file aside and retry.")


def release_asset(url, name, sha256):
    output = ROOT / "SAMOT/checkpoints" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        check(output, sha256)
    else:
        with NamedTemporaryFile(prefix=name + ".", dir=output.parent, delete=False) as entry:
            temporary = Path(entry.name)
            try:
                with urlopen(url, timeout=60) as response:
                    copyfileobj(response, entry, length=1024 * 1024)
                entry.flush()
                check(temporary, sha256)
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
    print(output)


def hf_weights(repo, revision, cache, patterns, sha256):
    path = Path(snapshot_download(repo_id=repo, revision=revision,
                                  cache_dir=ROOT / "runtime" / cache,
                                  allow_patterns=patterns))
    check(path / "model.safetensors", sha256)
    print(path)


def main():
    if not (ROOT / "SAMOT/samot/predictor.py").is_file():
        raise SystemExit("Run bash scripts/setup_samot.sh before downloading weights.")
    release_asset(GITHUB + "/happylife-pk/SAMOT/releases/download/v1.0.1/samot_r50.pth",
                  "samot_r50.pth", "694d96194a55968ebeb608675c1eb04cbc9b11553e1ac1bb5160f695e0128c67")
    release_asset(GITHUB + "/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth",
                  "vggish-10086976.pth", "10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b")
    hf_weights("timm/vit_small_patch16_dinov3.lvd1689m",
               "3bf4720a82ec2066db88137180ff1f83a675cef0", "dino_hub",
               ["model.safetensors"], "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040")
    hf_weights("facebook/pe-av-base", "1c4c329b78d80a18d860ebfb05daebff4bc44518", "peav_hub",
               ["model.safetensors", "config.json"],
               "c87718fb93e00f3b2e5c886b3a6a589ee3bc3d29ea0c1a2e1f6b1e141c19170e")


if __name__ == "__main__":
    main()
