"""Shared helpers: paths, config, seeds, prediction files, the test-set guard."""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    import yaml
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def set_seed(seed=None):
    seed = load_config()["seed"] if seed is None else seed
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
    return seed


def out_dir(*parts):
    p = ROOT.joinpath("outputs", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def require_final(split, final):
    """Test-set guard: the TEST split can only be used with --final (run once, at the end)."""
    if split == "test" and not final:
        raise SystemExit(
            "Refusing to use the TEST split without --final. "
            "Tune on validation; run the test evaluation once, at the very end."
        )


def finish_sentence(text):
    """Drop a last sentence cut by the token limit; if it is the only one, just close it."""
    text = text.strip()
    if not text or re.search(r"[.!?][\"')]*$", text):
        return text
    m = re.match(r"(.*(?<!Mr)(?<!Ms)(?<!Mrs)(?<!Dr)[.!?][\"')]*)\s+(?=[A-Z#\"'])", text)
    return m[1] if m else re.sub(r"[,;:\s]*#?$", "", text) + "."


def save_predictions(system, split, preds):
    """preds: dict dialogue_id -> summary. Saved as JSON rows {id, prediction} (required deliverable)."""
    path = out_dir("predictions") / f"{system}__{split}.json"
    rows = [{"id": i, "prediction": preds[i]} for i in sorted(preds)]
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def load_predictions(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {r["id"]: r["prediction"] for r in rows}
