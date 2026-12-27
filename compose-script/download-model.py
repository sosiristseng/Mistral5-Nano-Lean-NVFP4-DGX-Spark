#!/usr/bin/env python3
"""Download or verify Hugging Face model weights into /model.

Skips both package installation and network access when SKIP_DOWNLOAD=1 or
when all shards referenced by consolidated.safetensors.index.json already exist.
"""
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    if os.environ.get("SKIP_DOWNLOAD") == "1":
        print("SKIP_DOWNLOAD=1; skipping model download.", flush=True)
        return

    model_dir = Path(os.environ.get("TARGET_DIR", "/model"))
    index_path = model_dir / "consolidated.safetensors.index.json"

    if os.environ.get("FORCE_DOWNLOAD") != "1" and index_path.is_file():
        try:
            shards = set(json.loads(index_path.read_text())["weight_map"].values())
            if shards and all(
                (model_dir / s).is_file() and (model_dir / s).stat().st_size > 0
                for s in shards
            ):
                print(
                    f"Model already complete at {model_dir} ({len(shards)} shards); "
                    "skipping download.",
                    flush=True,
                )
                return
        except Exception as exc:
            print(
                f"Could not verify existing shards ({exc}); resuming download.",
                flush=True,
            )

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Installing huggingface_hub...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q", "huggingface_hub"]
        )
        from huggingface_hub import snapshot_download

    repo = os.environ["HF_MODEL_REPO"]
    token = os.environ.get("HF_TOKEN") or None
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo} -> {model_dir} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=str(model_dir), token=token)
    print("Model download complete.", flush=True)


if __name__ == "__main__":
    main()
