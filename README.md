# Dialogue summarization on DialogSum

ESILV NLP mini-project, Part A: a classical system against a fine-tuned transformer.
Dataset: [`knkarthick/dialogsum`](https://huggingface.co/datasets/knkarthick/dialogsum) (CC BY-NC-SA 4.0).

## Results (validation, 500 dialogues, 1 reference)

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| First 23 words (baseline) | 28.5 | 7.7 | 22.6 |
| Qwen2.5-1.5B, 3 examples | 34.5 | 11.9 | 28.6 |
| **Classical system** | 38.6 | 14.9 | 31.3 |
| Flan-T5-small, fine-tuned | 45.6 | 20.4 | 37.2 |
| **Flan-T5-base, fine-tuned** | 49.5 | 24.2 | 41.6 |

The test set has not been used yet. Confidence intervals, ablations and error analysis are in `report/report.md`.

## Setup
Python 3.12. Locally, install PyTorch first (Colab already has it).
```
pip install torch
pip install -r requirements.txt
python -m nltk.downloader punkt_tab
python tests/test_smoke.py
python tests/test_classical.py
```

## Run
```
python scripts/00_data_analysis.py                  # dataset statistics
python scripts/01_run_baselines.py                  # baselines
python scripts/02_run_classical.py                  # classical system: train + predict (CPU, a few minutes)
python scripts/02_run_classical.py --ablations      # remove one component at a time
python scripts/02_run_classical.py --sumy           # textbook methods for comparison
python scripts/06_evaluate_all.py --split validation --ci
```
The transformer needs a GPU; the Colab notebooks run everything:
`T1_T2_T3_train` (fine-tuning, decoding), `T4_T6_curve_and_llm` (less data, Qwen prompting), `T3b_length_and_size` (length limit, Flan-T5-small).

Final test run, once per system:
```
python scripts/01_run_baselines.py --split test --final
python scripts/02_run_classical.py --split test --final
python scripts/04_predict_seq2seq.py --ckpt checkpoints/t5base_full --name t5base_final --split test --final \
       --beams 4 --length_penalty 1.0 --max_new_tokens 80 --no_repeat 0 --finish
python scripts/06_evaluate_all.py --split test --final --ci
```

## Files
- `src/dsproj/`: `rewrite.py` (first to third person rules), `classical.py`, `baselines.py`, `metrics.py`, `data.py`
- `scripts/`: one script per experiment
- `outputs/predictions/`: summaries of every system; `outputs/runs/`: settings and scores; `outputs/costs.csv`: time and hardware
- `report/`: the report (AI assistance is declared in appendix C)

Seed 42 everywhere. Scripts refuse the test split without `--final`.
