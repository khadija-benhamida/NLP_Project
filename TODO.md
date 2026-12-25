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

## 3. Data analysis
- [x] `scripts/00_data_analysis.py` run; results in `outputs/data_stats.md`; section 1 of `report/report.md` filled
- [ ] Read section 1.3 of the report together and check each claim against the samples
- [ ] Section 1.5 (opinions in the conversations): fill after the 80 polarity labels

## 4. Evaluation harness and baselines
- [x] Multi-reference ROUGE, bootstrap CIs, prediction files (`id`, `prediction`), cost log, test guard, offline tests
- [x] 4 baselines on validation (`outputs/results_validation.md`); section 2.1 and 4.1 of the report updated

## 5. Written decisions
- [x] `PROTOCOL.md` (splits, selection rule, noise rule, manual-evaluation rubric); `FAILURES.md` started
- [ ] Both read `PROTOCOL.md` and agree; fix it before any model run

## Transformer part (Student B)
### T0 dry-run
- [x] Scripts restored and updated for transformers 5.27 (`warmup_ratio` removed -> `warmup_steps`; `dtype`)
- [x] CPU: flan-t5-small fine-tuned on 32 examples, predictions on 10, scored; guards refuse the test split
- [x] CPU: decoder-only prompting script tested (SmolLM2-135M-Instruct, 1-shot, 4 dialogues)
- [x] Colab T4 (fp32): 7.69 training examples/s on 1,000 examples -> full run (12,460 x 3 epochs) about 81 min; inference 0.53 s/dialogue (`outputs/runs/T0_gpu_measured.json`)
- [x] `--ckpt_root` (checkpoints on Drive) and `--resume` added and tested on CPU
### T1 + T2 + T3 (one Colab notebook: `notebooks/T1_T2_T3_train.ipynb`, about 2 h in total, resumable)
- [x] `09_decode_sweep.py` written and tested on CPU (model loaded once, one-at-a-time sweep, paired CI best-vs-default, no test option)
- [x] Notebook run on Colab (T4): T1 zero-shot and T2 fine-tuning done; validation ROUGE-1/2/L 30.1/11.3/25.7 and 45.1/21.5/37.9 (report 4.1)
- [x] Copy `results_T1_T2_T3.zip` into the repo (outputs/runs, costs.csv, predictions), commit; add the T3 sweep table to the report
- [x] T2 cost recovered from the Colab `costs.csv` (now in `outputs/costs.csv`): training 4,973 s = 82.9 min on a Tesla T4, fp32, 247.6M trainable parameters; inference on 500 validation dialogues 147.8 s (zero-shot: 141.7 s). The `train_runtime_s: 0.0` in the run json comes from a later resumed run and is not the cost
- [x] T1-T3 predictions and run files are in the repo; T3 sweep: best = beams 4, lp 1.0, max 60, no n-gram blocking (ROUGE-1/2/L 49.4/24.1/41.5 on validation, +4.3 ROUGE-1 over the default, CI excludes 0)
- [x] Garbled speaker tags counted: 30.6% of summaries with default decoding, 4.8% with `no_repeat=0`
- [ ] Optional: test combinations of settings (sweep was one-at-a-time) and look at the 24 remaining malformed tags; consider a tag check after generation
- [ ] The T2 run json (`t5base_full.json`) still shows `train_runtime_s` 0.0; the cost is in `costs.csv` (4,973 s)
- [x] First failures logged in `FAILURES.md` (dev_0, dev_1, dev_2, dev_10, dev_101, dev_104); add one per system for the final report
- [ ] Each student: complete appendix C (what you wrote, changed, rejected) and be able to explain every part
### T4 + T6 (one Colab notebook: `notebooks/T4_T6_curve_and_llm.ipynb`, about 45-60 min, skips finished steps)
- [x] `10_data_curve.py` (scores every point from its prediction file; plot) and short few-shot examples in `05` tested on CPU
- [x] Run the notebook (20 Dec): Flan-T5-base on 500 and 2,000 examples + zero-shot with the frozen decoding; Qwen2.5-1.5B-Instruct zero-shot and 3-shot (0.5B optional)
- [x] Extract `results_T4_T6.zip` into the project folder, then add the curve (report 4.3) and the LLM rows (4.1, 4.7)
- [x] Check the Qwen2.5 licences on the model cards (appendix B): Apache 2.0 for 0.5B and 1.5B Instruct; Flan-T5-base re-checked, Apache 2.0
- [x] Validation results: curve 0 / 500 / 2,000 / all = ROUGE-1 31.0 / 45.5 / 46.5 / 49.4; Qwen2.5-1.5B zero-shot 28.8, 3-shot 34.5; Qwen2.5-0.5B 3-shot 29.9 (report 2.3, 4.1, 4.3, 4.7)
### Transformer audit (25 Dec)
- [x] Audit of the validation outputs: 90/500 summaries hit the 60-token limit (78 end mid-sentence); all 24 remaining malformed tags are cut at the limit; 16 summaries repeat a 4-gram with n-gram blocking off; 8 inputs over 512 tokens (report 4.1, FAILURES.md)
- [x] Fixed `09_decode_sweep.py` (crashed in grid mode when the default setting is not in the grid); `data.py` falls back to the CSV files when Smart App Control blocks pyarrow; requirements.txt completed (Part B libraries, matplotlib)
- [x] T3b run (25 Dec): 80 tokens frozen (mean ROUGE +0.20, CI [+0.01, +0.41]; cut summaries 78 -> 20, malformed tags 24 -> 3); Flan-T5-small 45.6 / 20.4 / 37.2 vs base 49.4 / 24.1 / 41.5 (report 2.3, 4.1, 4.3, 4.7)
- [x] Was: push, then run `notebooks/T3b_length_and_size.ipynb` (about 15 min on a T4; + 35 min for the optional Flan-T5-small); extract `results_T3b.zip`; freeze the limit; update report 2.3 / 4.1 / 4.3 and the frozen command below
### Next
- [ ] T7 final test | T8 analysis
### Part B (code done, CPU only; see README "Part B")
- [x] Pipeline: polarity (VADER vs RoBERTa, shared aggregation rule), setting classifier (train weak labels), BM25 / dense / hybrid search, verifiable synthesis, evaluation scripts 11-15; offline tests `tests/test_partb.py`; dry run on train passes
- [x] Label sheets drawn (seed 42): `annotation/polarity_eval_A.csv` (80), `polarity_eval_B.csv` (30), `polarity_dev.csv` (40 train, seed 43)
- [ ] Both students: agree on `annotation/guidelines.md` (draft) and on the 8 draft requests in `annotation/search_requests.csv`; set `status` to `final` and commit BEFORE any real search run
- [ ] Label `polarity_dev.csv` (one student), run `13_partb_polarity.py` to tune
- [ ] Label `polarity_eval_A.csv` (student A, 80) and `polarity_eval_B.csv` (student B, 30) independently, without opening `outputs/partb/`; run 13, resolve `polarity_disagreements.csv`, run 13 again
- [ ] Run `14_partb_search.py`, judge `relevance_judgments.csv` and `synthesis_check.csv` (both students on some pairs), run `15_partb_search_eval.py`
- [ ] Report: 1.5 (opinions), 4.4-4.6 results, Part B costs (4.7), appendix A (guidelines); after the final test run, re-run 14 so test dialogues show the Flan-T5 summary instead of the lead-2 placeholder
