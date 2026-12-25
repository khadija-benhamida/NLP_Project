# Experimental protocol (decisions made BEFORE building the systems)

These rules are fixed now so that no choice can be influenced by test results. The report's "Experimental setup"
section is written from this file. Change a rule only by writing the change and the reason at the bottom.

## 1. What each split is used for
| Split | Used for | Never used for |
|---|---|---|
| train (12,460) | Learning (fine-tuning, classical features and labels), baseline parameters (N words, constant summary), Part B development | Final scores |
| validation (500, 1 reference) | Choosing methods, prompts, thresholds, hyperparameters, decoding settings (Part A); half of the Part B collection | Final scores |
| test (500 dialogues x 3 references) | One final evaluation of Part A; half of the Part B collection | Any choice or tuning |

The test split is behind a `--final` flag in every script. It is run once, after all settings are frozen, and the
report says so. A bug found after the test run is fixed and re-run only if the fix is reported as such.

## 2. How the best setting is chosen
- **Selection score = mean of ROUGE-1, ROUGE-2 and ROUGE-L F1 on validation.** Validation has 1 reference, test has 3, so
  absolute validation scores are lower than test scores; only the ranking of settings is used.
- **ROUGE rewards length matching**, so every table also shows the average summary length next to the references'
  (about 17 words in test, not counting the `#Person#` tags; the result tables split on spaces and count the tags,
  where a reference has about 20.9 words on validation). A setting that wins only because it is longer or shorter is noted, not hidden.
- **Noise rule:** if two settings differ by less than the 95% bootstrap confidence interval (`06_evaluate_all.py --ci`,
  or `paired_bootstrap` in `metrics.py`), choose the simpler or cheaper one.
- **Transformer system (T2/T3):** the training hyperparameters are fixed in advance (Flan-T5-base, lr 3e-4, batch 16,
  3 epochs, 512/64 tokens) and not tuned; the epoch is chosen by validation loss. Decoding (beams, length penalty, max
  tokens, no-repeat) is tuned afterwards with `scripts/09_decode_sweep.py`, one-at-a-time around the default, on
  validation only (the script has no test option). The chosen setting is frozen before the test run.
- **Seed 42** everywhere; model training and sampling use it.

## 3. Evaluation harness
- ROUGE-1/2/L, `rouge_score` package, stemmer on, F1 x 100, best of the 3 references per dialogue, averaged over
  dialogues. Unit = dialogue (test rows `test_N_1/2/3` are grouped).
- Predictions saved as `outputs/predictions/<system>__<split>.json` with fields `id` and `prediction` (deliverable).
- Every run logs hardware, time and parameters in `outputs/costs.csv`.
- All systems and baselines are scored on the same 500 test dialogues.

## 4. Baselines (parameters from train only)
Lead-1, Lead-2, first N words (N = mean train summary length), and one **constant summary** (the train summary with the
best average unigram F1 against other train summaries). The constant baseline shows how much ROUGE comes from style
alone, without reading the dialogue.

## 5. Complementary evaluation (brief rule 3.5.5: both options, to be safe)
**(a) Blind manual evaluation** (`07_make_manual_eval.py`, `08_score_manual_eval.py`)
- 30 random test dialogues (seed 42). For each: the summary of every system plus a hidden human reference (control),
  shuffled, system names hidden.
- Two raters score independently on a 1-5 scale. Score the first 5 dialogues together to calibrate, then separately.
- **Correctness (no invented facts):** 5 = every statement is in the dialogue; 3 = one small error or unsupported detail;
  1 = main fact wrong or invented.
- **Coverage (main points present):** 5 = all main points; 3 = about half; 1 = main point missing.
- **Fluency (reads as correct English, third person):** 5 = natural; 3 = understandable with errors or copied
  first-person text; 1 = broken.
- Agreement: quadratic-weighted Cohen's kappa per criterion. Disagreements of 2+ points are discussed and described.
**(b) Faithfulness proxy:** share of names and numbers in a summary that appear in the dialogue. Cheap and automatic;
it misses paraphrases and non-name facts, so it supports but never replaces (a).

## 6. Failures log
`FAILURES.md`: every time a system produces a clearly bad output, add the dialogue id, system, what went wrong, and why.
It feeds the success/failure examples and the error-type counts of the report.

## 7. Rules from the brief to keep in mind
- No closed or paid APIs for any system, including Part B and any "judge".
- Cite every paper, model, dataset, code and tutorial, with the licence of each model.
- Disclose any AI-assistant use in an appendix.
- Every team member must be able to explain every part.

## 8. Part B (decided before any labelling or search on the collection)
- **Collection:** 500 validation + 500 test dialogues. Their references and topics are never used by the tool.
  Validation topics are used only to measure the setting classifier.
- **Development on train only:** pipeline checks run with `--dry N` on train dialogues; the polarity rule is tuned on
  40 labelled train dialogues (`polarity_dev.csv`, seed 43); the setting classifier is trained on train weak labels.
- **Polarity evaluation:** 80 collection dialogues drawn with seed 42; the first 30 labelled independently by both
  students (kappa on the labels before discussion); never used for tuning; nobody opens the predictions before
  finishing their labels.
- **Methods compared:** polarity VADER (classical) vs RoBERTa sentiment (transformer), same aggregation rule; search
  BM25 vs dense vs hybrid, same criteria filter.
- **Requests:** at least 6 (here 8), written and committed with `status=final` before the first real search run;
  relevance judged on the pooled, shuffled top-10s without the method's name. P@5 and P@10; a list shorter than 10
  counts missing ranks as not relevant.
- **Synthesis:** every statement checked against the returned conversations and the true labels.

## Changes to this protocol
- 25 Dec 2026, before any test run: the decoding was not frozen yet after all. An audit of the validation outputs showed that 18% of the summaries reach `max_new_tokens=60` (the largest value of the T3 sweep). The limit is swept again on validation (60 / 80 / 100 / 128, other settings unchanged, `notebooks/T3b_length_and_size.ipynb`) with the same selection rule; the setting is frozen after that sweep. Result (25 Dec): 80 tokens, frozen: `--beams 4 --length_penalty 1.0 --max_new_tokens 80 --no_repeat 0`. The data-efficiency points (500 / 2,000) keep the 60-token setting and say so.
