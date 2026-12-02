import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from time import sleep
from urllib.request import urlopen

from src.agent.model_spec import REPOSITORY, REVISION

MIRROR_REVISION = "7c9709d23bd2136dac1d6ea1fe30f4107d681cd6"
TOKENIZER_FILES = {"config.json", "generation_config.json", "merges.txt", "tokenizer.json",
                   "tokenizer_config.json", "vocab.json", "model.safetensors.index.json"}


def verified(path: Path, remote: dict) -> bool:
    if not path.is_file() or path.stat().st_size != remote["size"]:
        return False
    if remote.get("lfs"):
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1(f"blob {remote['size']}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == (remote["lfs"]["sha256"] if remote.get("lfs") else remote["blobId"])


def main():
    parser = argparse.ArgumentParser(description="Fetch and verify the pinned Hugging Face Qwen3-8B snapshot.")
    parser.add_argument("--directory", type=Path, default=Path("data/model"))
    parser.add_argument("--mirror", choices=("hf", "modelscope"), default="hf",
                        help="Use ModelScope for weight bytes, verified against the pinned HF manifest.")
    parser.add_argument("--direct-mirror", action="store_true", help="Bypass the shell proxy only for mirror weight URLs.")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    manifest_path = args.directory / "hf-revision.json"
    if not manifest_path.exists():
        url = f"https://huggingface.co/api/models/{REPOSITORY}/revision/{REVISION}?blobs=true"
        with urlopen(url, timeout=30) as response:
            payload = response.read()
        manifest_path.write_bytes(payload)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("sha") != REVISION:
        raise ValueError(f"Incorrect snapshot revision in {manifest_path}.")
    files = [entry for entry in manifest["siblings"]
             if entry["rfilename"] in TOKENIZER_FILES or entry["rfilename"].endswith(".safetensors")]

    def fetch(remote):
        name = remote["rfilename"]
        path = args.directory / name
        if verified(path, remote):
            print(f"Verified {path}", flush=True)
            return
        partial = path.with_suffix(path.suffix + ".part")
        if partial.is_file() and partial.stat().st_size >= remote["size"] and not verified(partial, remote):
            raise ValueError(f"Unexpected existing partial file {partial}. Move it before retrying.")
        if not partial.exists() or partial.stat().st_size != remote["size"]:
            mirror = args.mirror == "modelscope" and remote.get("lfs") and name.endswith(".safetensors")
            url = (
                f"https://modelscope.cn/models/{REPOSITORY}/resolve/{MIRROR_REVISION}/{name}"
                if mirror else f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}?download=true"
            )
            command = ["curl", "--fail", "--location", "--silent", "--show-error",
                       "--connect-timeout", "15", "--speed-limit", "50000", "--speed-time", "60",
                       "-C", "-", "-o", str(partial), url]
            if mirror and args.direct_mirror:
                command[1:1] = ["--noproxy", "*"]
            for attempt in range(8):
                returned = subprocess.run(command).returncode
                if returned == 0 or (partial.exists() and partial.stat().st_size == remote["size"]):
                    break
                if attempt == 7:
                    raise RuntimeError(f"curl exited with code {returned} after eight attempts for {name}.")
                sleep(min(2 ** attempt, 16))
        if not verified(partial, remote):
            raise ValueError(f"Byte size or checksum mismatch for {partial}.")
        partial.replace(path)
        print(f"Verified {path}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(fetch, files))


if __name__ == "__main__":
    main()
