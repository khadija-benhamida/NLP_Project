"""Part B split audit. Only filtered training records leave this function."""
import hashlib

from .data import load_items
from .utils import load_config


def normalized(text):
    return " ".join(text.casefold().split())


def fingerprint(items):
    digest = hashlib.sha256()
    for item in sorted(items, key=lambda x: x["id"]):
        digest.update((item["id"] + "\0" + item["dialogue"] + "\0").encode())
    return digest.hexdigest()


def development_data():
    train, validation, test = [load_items(s) for s in ("train", "validation", "test")]
    official = validation + test
    texts = {i["dialogue"] for i in official}
    keys = {normalized(t) for t in texts}
    excluded, development = [], []
    for item in train:
        if normalized(item["dialogue"]) in keys:
            excluded.append(item["id"])
        else:
            development.append(item)

    checks = {
        "train": len(train), "validation": len(validation), "test": len(test),
        "official_unique_ids": len({i["id"] for i in official}),
        "official_unique_texts": len(texts), "official_normalized_texts": len(keys),
        "all_unique_ids": len({i["id"] for i in train + official}),
        "train_rows_from_reference_counts": sum(len(i["refs"]) for i in train),
        "train_items_with_one_row": sum(len(i["refs"]) == 1 for i in train),
        "excluded_rows": len(excluded), "excluded_unique_train_ids": len(set(excluded)),
        "development": len(development),
        "remaining_overlap": sum(normalized(i["dialogue"]) in keys for i in development),
    }
    expected = dict(train=12460, validation=500, test=500, official_unique_ids=1000,
                    official_unique_texts=1000, official_normalized_texts=991,
                    all_unique_ids=13460, train_rows_from_reference_counts=12460,
                    train_items_with_one_row=12460, excluded_rows=34,
                    excluded_unique_train_ids=34, development=12426, remaining_overlap=0)
    if checks != expected or any(not i["id"].startswith("train_") for i in train):
        raise ValueError(f"Unexpected DialogSum split integrity: {checks}")
    return development, {
        "dataset": load_config()["dataset"],
        "normalization": "Unicode casefold, strip and collapse whitespace",
        "checks": checks, "excluded_train_ids": sorted(excluded),
        "sha256_id_dialogue": {"official": fingerprint(official),
                               "development": fingerprint(development)},
    }
