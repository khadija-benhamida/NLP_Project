# Steps 1-2 (Part A, before any system)

## 1. Setup and sanity check
- [x] Virtual environment, `pip install -r requirements.txt`, `python tests/test_smoke.py`
- [x] Seed fixed (42, `config.yaml`)
- [x] Test set decided: all 500 dialogues, no subset (`outputs/test_subset_decision.json`)

## 2. Load and understand the data
- [x] Download DialogSum; splits checked: train 12,460, validation 500, test 1,500 rows = 500 dialogues x 3 references
- [x] Test rows grouped by dialogue (`test_0_1/2/3` -> `test_0`)
- [ ] Read the 15 sample dialogues in `outputs/data_overview.md` by hand (tags, phrasing, odd spacing, names vs tags)
- [x] Dataset licence checked on the card: cc-by-nc-sa-4.0 (cite it in the report)
