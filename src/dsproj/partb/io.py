"""Paths, collection loading and annotation-sheet I/O shared by the Part B scripts.

--dry N (every Part B script): the collection is replaced by N random TRAIN dialogues and every output goes to
outputs/tmp/partb_dry/, so the whole pipeline can be developed and tested without looking at the real collection.
"""
import csv
import json
import random

from ..baselines import lead_turns
from ..data import load_items
from ..utils import ROOT, load_config, load_predictions

ANN = ROOT / "annotation"


def out_root(dry):
    p = ROOT / "outputs" / ("tmp/partb_dry" if dry else "partb")
    p.mkdir(parents=True, exist_ok=True)
    return p


def collection(dry=0, seed=42, exclude=()):
    """Real collection: the 500 validation + 500 test dialogues (one copy of each test dialogue).
    Dry run: `dry` random train dialogues (excluding `exclude` ids)."""
    if dry:
        pool = [it for it in load_items("train") if it["id"] not in set(exclude)]
        return random.Random(seed).sample(pool, dry)
    return load_items("validation") + load_items("test")


def summaries_for(items, dry=False):
    """id -> summary shown with a result: the Part A system's prediction if it exists, else lead-2 (marked)."""
    found = {}
    if not dry:
        for rel in load_config()["part_b"]["summaries"]:
            p = ROOT / rel
            if p.exists():
                found.update(load_predictions(p))
    def lead2(it):
        words = lead_turns(it, 2).split()
        return "[lead-2] " + " ".join(words[:40]) + (" ..." if len(words) > 40 else "")
    return {it["id"]: found.get(it["id"]) or lead2(it) for it in items}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_sheet(path, header, rows):
    """CSV with a BOM so that Excel opens it in UTF-8; dialogues keep their line breaks inside the cell."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_sheet(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = f.readline()
        f.seek(0)
        delim = ";" if header.count(";") > header.count(",") else ","  # Excel in French saves with ';'
        return list(csv.DictReader(f, delimiter=delim))
