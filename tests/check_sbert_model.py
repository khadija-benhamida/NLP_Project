"""Check the local model against direct masked mean pooling on short queries."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / ".cache/sbert-libs"), str(root / "src"), str(root / "scripts")]
import torch
import numpy as np
from dsproj.semantic import Encoder
from part_b_bm25 import DEV_QUERIES

encoder = Encoder()
batch = encoder.tokenizer(list(DEV_QUERIES), padding=True, return_tensors="pt").to(encoder.device)
with torch.inference_mode():
    hidden = encoder.model(**batch).last_hidden_state
    mask = batch.attention_mask.unsqueeze(-1)
    direct = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))
actual, _ = encoder.encode(list(DEV_QUERIES))
np.testing.assert_allclose(actual, direct.cpu().numpy(), atol=1e-5)
print("Direct pooling OK")
