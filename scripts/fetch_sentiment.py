"""Download pinned Cardiff NLP model files only. No dataset access."""
import hashlib
from pathlib import Path
import requests

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
REV = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
SAFE = "d616e2bdfcdb0ca89d9b6efc4909e1db063af290"
PATH = Path(__file__).resolve().parents[1] / ".cache" / SAFE

if __name__ == "__main__":
    PATH.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "model.safetensors"):
        rev = SAFE if name.endswith("safetensors") else REV
        dest = PATH / name
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            with requests.get(f"https://huggingface.co/{MODEL}/resolve/{rev}/{name}", stream=True, timeout=90) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for block in r.iter_content(1024**2):
                        f.write(block)
            tmp.replace(dest)
        with dest.open("rb") as f:
            print(name, hashlib.file_digest(f, "sha256").hexdigest(), flush=True)
