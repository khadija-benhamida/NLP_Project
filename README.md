# Summarizing and searching conversations (ESILV NLP mini-project)

Current scope: **steps 1 and 2 of Part A only** (setup, then load and understand the data).
Data: `knkarthick/dialogsum` (Hugging Face, public, licence on the dataset card: cc-by-nc-sa-4.0).
Brief: `docs/enonce-mini-projet.pdf`. Later steps (baselines, classical system, transformer, Part B) are not in this
folder yet; earlier drafts of them are kept outside the project in `dialogsum-project_archive_later_steps`.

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

## Layout
- `src/dsproj/`: `utils.py` (config, seed, paths), `data.py` (parse turns, group the 3 test references)
- `scripts/`: `00a_explore_data.py` | `tests/`: offline smoke test | `outputs/`: data overview, test-set decision
- `docs/`: brief and project summary
