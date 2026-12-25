# Dialogue summarization on DialogSum

ESILV NLP mini-project, Part A: a classical system against a fine-tuned transformer.
Dataset: [`knkarthick/dialogsum`](https://huggingface.co/datasets/knkarthick/dialogsum) (CC BY-NC-SA 4.0).

## Results (test, 500 dialogues, 3 references)

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| First 23 words (baseline) | 33.0 | 10.4 | 26.3 |
| Qwen2.5-1.5B, 3 examples | 40.4 | 16.9 | 34.1 |
| **Classical system** | 40.9 | 17.3 | 33.6 |
| Flan-T5-small, fine-tuned | 50.1 | 25.1 | 42.1 |
| **Flan-T5-base, fine-tuned** | 53.4 | 28.4 | 45.3 |

The test set was run once, with `notebooks/T7_final_test.ipynb`. Validation results, confidence intervals, ablations and error analysis are in `report/report.md`.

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
python -m nltk.downloader vader_lexicon
python scripts/00b_opinions.py                      # how often dialogues express opinions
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
