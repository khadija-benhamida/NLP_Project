"""Sentence-BERT retrieval with full token coverage and normalized vectors."""
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d"


def chunks(ids, width):
    return [ids[i:i + width] for i in range(0, len(ids), width)]


def normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid embedding")
    return matrix / norms


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.path = (Path.home() / ".cache/huggingface/hub" /
                     ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.path, local_files_only=True).eval().to(self.device)
        self.limit = json.loads((self.path / "sentence_bert_config.json").read_text())["max_seq_length"]
        self.width = self.limit - self.tokenizer.num_special_tokens_to_add()
        self.dim = self.model.config.hidden_size
        self.version = f"{MODEL}@{REVISION}:turns-space:masked-mean:weighted-v1:{self.width}"

    def encode(self, texts):
        import torch
        tokens = self.tokenizer(texts, add_special_tokens=False, truncation=False,
                                verbose=False)["input_ids"]
        lengths = [len(t) for t in tokens]
        if min(lengths) == 0:
            raise ValueError("Empty token sequence")
        parts = [(i, piece) for i, ids in enumerate(tokens) for piece in chunks(ids, self.width)]
        parts.sort(key=lambda pair: len(pair[1]))
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for offset in range(0, len(parts), 64):
                group = parts[offset:offset + 64]
                sequences = [self.tokenizer.build_inputs_with_special_tokens(p) for _, p in group]
                batch = self.tokenizer.pad({"input_ids": sequences}, return_tensors="pt",
                                           verbose=False).to(self.device)
                if batch.input_ids.shape[1] > self.limit:
                    raise ValueError("Sequence exceeds model limit")
                hidden = self.model(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
                for (i, piece), vector in zip(group, pooled):
                    vectors[i] += len(piece) * vector
        covered = sum(len(p) for _, p in parts)
        if covered != sum(lengths):
            raise ValueError("Token loss")
        return normalize(vectors), dict(limit=self.limit, content_limit=self.width,
            max_content_tokens=max(lengths), over_limit=sum(n > self.width for n in lengths),
            chunks=len(parts), covered_tokens=covered, dropped_tokens=sum(lengths) - covered)


class SemanticIndex:
    def __init__(self, items, encoder, cache):
        self.encoder = encoder
        self.ids = [i["id"] for i in items]
        texts = [" ".join(t for _, t in i["turns"]) for i in items]
        key = hashlib.sha256(json.dumps([encoder.version, self.ids, texts]).encode()).hexdigest()
        cache.mkdir(parents=True, exist_ok=True)
        self.file = cache / (key + ".npz")
        self.hit = self.file.exists()
        if self.hit:
            with np.load(self.file, allow_pickle=False) as data:
                self.matrix = data["vectors"]
                self.stats = json.loads(str(data["stats"]))
        else:
            self.matrix, self.stats = encoder.encode(texts)
            temp = self.file.with_suffix(".tmp.npz")
            np.savez(temp, vectors=self.matrix, stats=json.dumps(self.stats))
            temp.replace(self.file)
        if self.matrix.shape != (len(items), encoder.dim) or not np.allclose(
                np.linalg.norm(self.matrix, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid index")

    def search(self, query, limit=10):
        if limit < 1:
            raise ValueError("Expected a positive result limit")
        if not query.strip():
            return []
        query_vector, _ = self.encoder.encode([query])
        scores = self.matrix @ query_vector[0]
        order = np.lexsort((self.ids, -scores))[:limit]
        return [{"rank": rank, "id": self.ids[i], "score": float(scores[i]), "term_scores": None}
                for rank, i in enumerate(order, 1)]
