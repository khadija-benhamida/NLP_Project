# Summarizing and searching conversations (ESILV NLP mini-project)

Current scope: **Part A**: data analysis, evaluation harness, baselines and the transformer system (Flan-T5-base),
plus the living report in `report/`, and the **Part B** pipeline (polarity, search, setting, synthesis; labels still to
annotate). The classical summarizer is not in this repository yet.
Data: `knkarthick/dialogsum` (Hugging Face, public, licence on the dataset card: cc-by-nc-sa-4.0).
Brief: `docs/enonce-mini-projet.pdf` (kept locally, not in the repository). Use of an AI coding assistant is declared
in appendix C of the report, as the brief requires.

Validation results so far (500 dialogues, 1 reference, not test results): best baseline ROUGE-1/2/L 28.5 / 7.7 / 22.6,
Flan-T5-base zero-shot 30.1 / 11.3 / 25.7, fine-tuned 45.1 / 21.5 / 37.9 with default decoding and 49.4 / 24.1 / 41.5
with the decoding tuned on validation (details in `report/report.md`, section 4.1).
Frozen decoding for the final test run (after the T3b length sweep): `--beams 4 --length_penalty 1.0 --max_new_tokens 80 --no_repeat 0`
(validation ROUGE-1/2/L 49.6 / 24.3 / 41.6). Flan-T5-small with the same recipe: 45.6 / 20.4 / 37.2.

## Step 1: setup and sanity check
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tests/test_smoke.py
```
- Seed: 42 (`config.yaml`). Test set: all 500 test dialogues, no subset (`outputs/test_subset_decision.json`).
- Python 3.12 was used locally.

## Step 2: load and understand the data
```powershell
python scripts/00a_explore_data.py
```
Downloads DialogSum, checks the split sizes (train 12,460 / validation 500 / test 1,500 rows = 500 dialogues x 3
references), groups the test rows by dialogue (`test_0_1/2/3` -> `test_0`), prints the licence from the dataset
card, and writes `outputs/data_overview.md` (10 train dialogues and 5 test dialogues to read by hand).

## Step 3: data analysis
```powershell
python scripts/00_data_analysis.py
```
Writes `outputs/data_stats.json` and `outputs/data_stats.md`: lengths, compression, back-channel share, reference
style, abstractiveness, topic noise, human ceiling (test) and extractive oracle (validation). Descriptive only.

## Steps 4 and 5: evaluation harness, baselines, protocol
```powershell
python scripts/01_run_baselines.py                       # lead-1, lead-2, first-N-words, constant summary (validation)
python scripts/06_evaluate_all.py --split validation --ci   # table with 95% bootstrap CIs -> outputs/results_validation.md
```
- Harness: `src/dsproj/metrics.py` (multi-reference ROUGE, bootstrap CIs, paired bootstrap, faithfulness proxy),
  `costs.py` (hardware/time/parameters -> `outputs/costs.csv`), `manual_eval.py` (blind scoring + kappa).
- Test split: every script refuses it without `--final`. Run it once, at the end: `06_evaluate_all.py --split test --final --ci`.
- Decisions fixed before the models: `PROTOCOL.md`. Bad outputs go in `FAILURES.md` from day one.
- Manual evaluation (at the end): `07_make_manual_eval.py` then `08_score_manual_eval.py`.

## Part A, System 2 (transformer)
| Script | Use |
|---|---|
| `03_finetune_seq2seq.py` | fine-tune Flan-T5 / BART on train (best checkpoint by validation loss); `--lora` optional |
| `04_predict_seq2seq.py` | summaries from a checkpoint or a hub model (zero-shot); decoding settings tuned on validation |
| `09_decode_sweep.py` | tune decoding settings of one model on validation (model loaded once; no test option) |
| `10_data_curve.py` | data-efficiency curve (0 / 500 / 2,000 / 12,460 training examples): table and plot |
| `05_run_llm_prompting.py` | small decoder-only instruction model, zero- or few-shot (prompt in `prompts/summarize.txt`) |

Each run writes `outputs/runs/<name>.json` (settings, losses, speed, time estimate) and a row in `outputs/costs.csv`.
Precision is chosen automatically: T5 in fp32 on a Colab T4, bf16 on A100/L4, fp32 on CPU.
Systems whose name starts with `dryrun` are ignored by `06_evaluate_all.py` unless named with `--systems`.

**T0 dry-run (done on CPU, 18 Dec 2026):** `flan-t5-small`, 32 examples, 1 epoch: training, saving, prediction,
scoring, cost log and both test-split guards work. CPU speed is about 0.5 examples/s, so real training needs a GPU.
GPU part: `notebooks/T0_gpu_dryrun.ipynb` (done, Colab T4: 7.7 training examples/s, full run about 81 min).

**T1 + T2 + T3:** open `notebooks/T1_T2_T3_train.ipynb` in Colab (File > Open notebook > GitHub > this repo) and run
the cells in order: zero-shot reference, full fine-tuning of Flan-T5-base (checkpoints on Google Drive, resumable),
decoding sweep, final validation table. About 2 hours on a free T4. Download `results_T1_T2_T3.zip` at the end.

**T3b (done 25 Dec):** `notebooks/T3b_length_and_size.ipynb` tests longer summary limits (60 / 80 / 100 / 128 tokens) on
validation with the full checkpoint on Drive, and optionally Flan-T5-small with the same recipe. Needs this repository
pushed first (Colab clones it). Download `results_T3b.zip` and extract it into the project folder.

## Part B (search and synthesis), CPU only
Collection: the 500 validation + 500 test dialogues. Developed on train: every script accepts `--dry N`, which uses N
random **train** dialogues as the collection and writes to `outputs/tmp/partb_dry/` (nothing is logged as a cost).

| Step | Script | Use |
|---|---|---|
| 1 | `11_partb_sheets.py` | draw the samples (seed 42) and write empty label sheets in `annotation/` (never overwrites) |
| 2 | `12_partb_predict.py` | turn opinion scores (VADER, RoBERTa sentiment) and setting classifier (TF-IDF + LR trained on train topics); about 10 min |
| 3 | `13_partb_polarity.py` | tune the polarity rule on the train dev labels, predict the collection; with labels: kappa, accuracy, macro-F1, confusion |
| 4 | `14_partb_search.py` | BM25 / dense / hybrid search with polarity and setting filters, ranked list + synthesis; `--query` for one request (demo) |
| 5 | `15_partb_search_eval.py` | P@5 and P@10 per request and method, synthesis check |

Human work, in this order (`annotation/guidelines.md`):
1. agree on `guidelines.md` and on `search_requests.csv`, set every request's `status` to `final`, commit both
   **before** running step 4 on the real collection (the brief: requests written before looking at the results);
2. label `polarity_dev.csv` (40 train dialogues; one student), then run step 3 to tune;
3. label `polarity_eval_A.csv` (80, student A) and `polarity_eval_B.csv` (30, student B) **independently**, without
   opening `outputs/partb/` (it holds the model predictions); run step 3, resolve `polarity_disagreements.csv`, run it again;
4. run step 4, judge `relevance_judgments.csv` (pooled and shuffled, method hidden) and `synthesis_check.csv`, run step 5.

Offline tests: `python tests/test_partb.py`.

## The report (`report/`)
`report/report.md` is the living report, structured like the brief's section 6.1 with a "Brief requires" checklist and
`TO DO` notes per section. Fill it as each step finishes. Build Word: `python report/build_docx.py`
(add `--no-notes` for the final version).

## Layout
- `src/dsproj/`: `utils.py`, `data.py` (turns, grouping), `metrics.py` (ROUGE, human ceiling), `classical.py`, `rewrite.py` (used by the analysis; the full classical system comes later)
- `src/dsproj/partb/`: `polarity.py`, `setting.py`, `search.py`, `synthesis.py`, `evaluation.py`, `io.py` | `annotation/`: guidelines, requests, label and judgement sheets
- `scripts/`: `00a_explore_data.py`, `00_data_analysis.py` | `tests/`: offline smoke test, `test_partb.py` | `outputs/`: overview, stats, test-set decision
- `report/`: living report (md + docx builder)
- `docs/`: brief and project summary
