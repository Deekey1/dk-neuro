from __future__ import annotations
import time
from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507"
TARGET_DIR = Path(__file__).resolve().parent / "checkpoints" / "Qwen3-30B-A3B-Instruct-2507"


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[DK NEURO] Downloading {MODEL_ID} into {TARGET_DIR} ...", flush=True)
    t0 = time.time()
    path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(TARGET_DIR),
        max_workers=8,
    )
    print(f"[DK NEURO] Download complete in {time.time() - t0:.1f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
