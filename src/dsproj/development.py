"""Load only the audited Part B development split from the local cache."""
import json
from pathlib import Path

import pyarrow as pa

from .data import group_dialogues
from .part_b_data import fingerprint
from .utils import ROOT


def load_development():
    audit = json.loads((ROOT / "outputs/part_b/integrity.json").read_text())
    excluded = set(audit["excluded_train_ids"])
    path = (Path.home() / ".cache/huggingface/datasets/knkarthick___dialogsum/default/0.0.0"
            / "a968e7aee0602e257935f1321a02e4287f7d5848/dialogsum-train.arrow")
    rows = pa.ipc.open_stream(str(path)).read_all().to_pandas()
    items = [i for i in group_dialogues(rows) if i["id"] not in excluded]
    if (len(items) != 12426 or len(excluded) != 34 or
            fingerprint(items) != audit["sha256_id_dialogue"]["development"]):
        raise ValueError("Unexpected development split")
    return items
