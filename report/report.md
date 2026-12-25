# Summarizing Conversations: Classical Methods vs. a Pretrained Transformer

ESILV, Natural Language Processing mini-project. Team: Khadija Benhamida (Part A), [teammate's name] (Part B). Deadline: 31 January 2027.

## 1. Data analysis

### 1.1 Dataset
We use the public Hugging Face dataset `knkarthick/dialogsum` (Chen et al., 2021, Findings of ACL), licence on the dataset card: CC BY-NC-SA 4.0. Each dialogue is a short two-person conversation with speakers anonymised as `#Person1#` and `#Person2#`, a human summary and a free-text topic. The splits match the brief: train 12,460 dialogues (1 reference), validation 500 dialogues (1 reference), test 1,500 rows which are 500 dialogues with 3 different human references each (ids such as `test_0_1`, `test_0_2`, `test_0_3` are the same dialogue). We group the test rows by dialogue, so the evaluation unit is the dialogue and every score uses its 3 references.

### 1.2 Statistics

| Statistic | train | validation | test |
|---|---|---|---|
| Dialogues | 12460 | 500 | 500 |
| Reference summaries (rows) | 12460 | 500 | 1500 |
| Words per dialogue (mean / median / p90 / max) | 121.49 / 107.0 / 206.0 / 952.0 | 119.96 / 106.5 / 202.1 / 459.0 | 124.76 / 110.0 / 212.1 / 726.0 |
| Turns per dialogue (mean / median) | 9.49 / 9.0 | 9.38 / 9.0 | 9.71 / 9.0 |
| Words per summary (mean / median / min / max) | 20.65 / 19.0 / 3.0 / 139.0 | 18.69 / 17.0 / 4.0 / 59.0 | 17.03 / 15.0 / 3.0 / 84.0 |
| Sentences per summary (mean) | 1.91 | 1.77 | 1.61 |
| Compression ratio (summary / dialogue words) | 0.17 | 0.156 | 0.137 |
| Share of back-channel turns | 0.054 | 0.051 | 0.061 |
| Share of dialogues with more than 2 speakers | 0.01 | 0.01 | 0.008 |
| Share of summaries starting with a tag | 0.717 | 0.754 | 0.711 |
| Novel unigrams in summaries | 0.315 | 0.329 | 0.353 |
| Novel bigrams in summaries | 0.702 | 0.723 | 0.766 |
| Distinct topics | 7434 | 455 | 1154 |

Source: `scripts/00_data_analysis.py` (descriptive statistics only, nothing was tuned on them). "Back-channel" turns are very short turns such as "Yes." or "Thank you.". "Novel" means a summary word (or word pair) that does not occur in the dialogue.

### 1.3 Observations
- **Short inputs, very short outputs.** A dialogue has about 120 words and 9 to 10 turns (90% are under about 210 words, with a long tail up to 952 words). A summary has 17 to 21 words and under two sentences, so the compression ratio is only 14 to 17%.
- **Test summaries are shorter than train summaries** (17.0 against 20.7 words on average; validation is in between with 18.7). We only observe this difference and do not know its cause. It means the length setting chosen on validation may be slightly too long for the test set.
- **Style of the references.** 71 to 75% of summaries start with a speaker tag; the others mostly start with a name taken from the dialogue (for example "Nathan", "Sarah" in the samples we read). The most frequent word after the leading tag is "tells", then "and" (as in "#Person1# and #Person2# ..."), "wants", "asks", "is", "helps". Summaries are third person, in the present tense, and tag-based.
- **Summaries are abstractive.** In the test set 35% of summary words and 77% of summary word pairs do not appear in the dialogue. An extractive oracle that picks the best single turn with the reference reaches only ROUGE-1/2/L = 33.5 / 16.9 / 28.4 on validation (38.4 / 18.2 / 31.1 with the best pair of turns; computed against a single reference, so not directly comparable with test scores). Any method that only copies turns is limited by this ceiling.
- **Humans do not fully agree.** Scoring each test reference against the other two gives ROUGE-1/2/L = 59.6 / 34.1 / 51.8. Even humans share only about 60% of their unigrams, so no system should be expected to approach 100. Caveat: systems are scored against all 3 references, a human reference against only 2, so these numbers are indicative.
- **Back-channel turns are rare** (5 to 6% of turns) but they are noise for sentence-ranking methods. Almost all dialogues have exactly two speakers (99%).
- **Topics are noisy.** There are 7,434 distinct topics in train and 1,154 in the 500 test dialogues. In the test set the 3 annotators give the same topic for only 4% of dialogues, and 3 different topics for 70%. We therefore do not use the `topic` field.
- **Text noise.** In the sample we read, some dialogues contain tokenisation artefacts ("I ' m", "pro - duction") and some references contain typos. This affects tokenisation and word-based matching.

- **Opinions are frequent but mild.** With the VADER lexicon (a turn counts when its score is at least 0.5 in absolute value), 60% of train dialogues have only positive turns, 6% only negative turns, 19% both and 15% neither (`scripts/00b_opinions.py`). Removing "thank you" and similar formulas changes these shares by less than 2 points, so politeness is not the main source. A lexicon misses irony and implicit complaints, so this is a rough picture.

### 1.4 What makes the tasks difficult
- **Part A.** References are abstractive and third person while the dialogue is first and second person, so copying turns scores low and needs a pronoun rewrite. The meaning is spread over several turns, and the human references differ from each other, so ROUGE is a noisy measure and cannot detect invented facts.

### 1.5 Design decisions that follow from the data
- Target 1 to 2 sentences and about 15 to 25 words per summary, with the exact cap chosen on validation.
- Convert first and second person to the speaker tags (rule-based rewrite for the classical system).
- Drop back-channel turns before ranking turns.
- Input limit of 512 tokens for the transformer: 255 of the 12,460 train inputs (2.0%) are longer and get truncated, so 98% fit.

---

## 2. Systems

### 2.1 Baselines
The brief requires at least one trivial baseline; it shows what the real systems add. We use four, all with parameters taken from the train split only, and no model:
- **Lead-1 and Lead-2:** the first one or two turns, written as `#Person1#: text`. They test the idea that the beginning of a dialogue states its purpose.
- **First N words:** the first N = 23 words of the dialogue (N is the mean train summary length, tags counted as words). It controls for length: it has the length of a real summary but no structure.
- **Constant summary:** one fixed sentence returned for every dialogue, namely the train summary with the best average unigram F1 against 500 other train summaries ("#Person2# tells #Person1# about the details of the job #Person1# is interested in and tells #Person1# how to apply for it."). It measures how much ROUGE comes from style and tag vocabulary alone, without reading the dialogue.

### 2.2 System 1, classical
Only techniques that predate pretrained transformers: hand-written rules, TF-IDF, graph centrality, n-gram counts and decision trees. The idea is *rewrite, rank, combine* (`src/dsproj/rewrite.py`, `classical.py`).

- **1. Segmentation.** Turns are split into sentences, because a turn is often as long as a whole summary. Greetings, fillers and names used to call someone are removed. Every sentence is a candidate. Shorter candidates cut at clause boundaries were tried and dropped (section 4.3).
- **2. Rewriting, before ranking.** The references are in the third person and the dialogue is not, so about 25 ordered rules turn each candidate into reported speech according to its dialogue act: request ("Could you open...?" -> "#Person1# asks #Person2# to open..."), yes/no and wh-question (the inversion is undone and the verb agreed: "Did you buy it?" -> "asks #Person2# if #Person2# bought it"), suggestion, advice, order, wish, opinion, statement. Pronouns become speaker tags. A "we" excludes the listener when it addresses "you" ("we will miss you") or when the speaker serves a customer ("Can I help you, sir?"). Rewriting comes first so that the ranker scores exactly the text that will be shown.
- **3. Ranking.** Supervised extraction in the spirit of Kupiec et al. (1995): gradient-boosted decision trees predict the ROUGE (mean of 1/2/L) of each candidate from 28 features we designed: position, dialogue act, speaker, length, digits and capitals, vague pronouns, type of the reply, similarity to the TF-IDF centroid, LexRank centrality, *word salience* (how often a dialogue word is kept in train summaries) and a bigram language model of train summaries. We predict a score rather than a yes/no label because several turns are partly useful.
- **4. Combination.** A second boosted model scores whole summaries: each of the 8 best candidates alone, and every ordered pair of them. It learns length, redundancy and the choice between one and two sentences together, where MMR (Carbonell & Goldstein, 1998) needs hand-set weights. It beats all 9 MMR settings on validation (mean ROUGE 28.3 against 27.2 for the best one), so our selection rule keeps it. For readability, a statement without a verb ("Usually, but not in bad weather") is never chosen if there is an alternative, a statement about "it" or "that" without context gets a malus of 0.02, and two sentences with the same beginning are joined with "and".
- **Training without leakage.** 35% of train gives the word statistics. The other 65% trains the ranker and the combiner by 3-fold cross-fitting: each dialogue is scored by a ranker that has not seen it, and the 3 models of each step are averaged at prediction time. Our first version used one fixed split; its mean ROUGE changed from 26.8 to 27.9 with the random seed alone (4 seeds, mean 27.4). Cross-fitting gives 27.9 to 28.3 (mean 28.1), so it is both better and more stable. Validation is used to choose the combination step and to read errors while writing the rules.

### 2.3 System 2, pretrained transformer
- **Model:** `google/flan-t5-base` from the Hugging Face Hub (encoder-decoder, 247.6M parameters, instruction-tuned T5; licence Apache 2.0 according to the model card, checked on 20 Dec 2026). Full fine-tuning, no adapters.
- **Why this model:** summarization maps a text to a new text, which suits an encoder-decoder; Flan-T5 can also be run without training, which gives a zero-shot comparison with the same weights; and the base size fits a free T4 (83 minutes of training). It is small enough to fine-tune all weights, so we did not need LoRA.
- **Input:** the prefix "Summarize the following dialogue: " followed by the raw dialogue with its `#Person1#` / `#Person2#` tags, truncated to 512 tokens (2.0% of train inputs). Target: the reference summary, at most 64 tokens. Same prefix for the zero-shot run and for fine-tuning.
- **Fine-tuning:** all 12,460 train dialogues, 3 epochs, learning rate 3e-4, batch size 16, 5% warm-up, weight decay 0.01, seed 42, fp32 on a Colab T4 (T5 is unstable in fp16 and the T4 has no native bf16). The epoch with the lowest validation loss is kept: epoch 2 (0.964; epoch 1 1.008, epoch 3 0.977). The hyperparameters were fixed in advance and not tuned.
- **Decoding:** 4 beams, length penalty 1.0, at most 80 new tokens, no n-gram blocking, and a last sentence cut by the limit is removed. All of this was chosen on validation only; the sweeps are in appendix G.
- **Data efficiency:** the same recipe (same hyperparameters, best epoch by validation loss, frozen decoding above) on random samples of 500 and 2,000 train dialogues (seed 42; the two samples are drawn independently, so the smaller one is not necessarily inside the larger). Results in section 4.3.
- **Inference-only decoder model (no training):** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters) and, as a smaller check, `Qwen/Qwen2.5-0.5B-Instruct` (0.49B), both Apache 2.0, run locally with the model's chat template, greedy decoding, at most 60 new tokens. The system prompt (`prompts/summarize.txt`) asks for one to three third-person sentences, the speaker tags written exactly as `#Person1#` / `#Person2#`, and no fact absent from the dialogue. Zero-shot, then 3-shot: three short train dialogues drawn with seed 42 (`train_9913`, `train_1763`, `train_377`) are given as earlier user/assistant turns, the same three for every dialogue.
- **Model size:** Flan-T5-small (77M) fine-tuned with exactly the same recipe and decoding, to measure what the larger model buys (section 4.3).

---

## 3. Experimental setup

- **Seed:** 42 for every random choice. **Test set:** all 500 test dialogues (3 references each), no subset, the same for all systems.
- **No tuning on test.** All choices (methods, prompts, thresholds, hyperparameters) are made on train and validation. The test split is run once, at the end, with a `--final` flag that the scripts require.
- **Use of each split.** Train: learning, baseline parameters. Validation: choosing methods, prompts, thresholds, hyperparameters and decoding settings. Test: one final evaluation.
- **Model selection.** The best setting is the one with the highest mean of ROUGE-1, ROUGE-2 and ROUGE-L on validation. Validation has one reference and test has three, so only the ranking of settings is used, not the absolute scores. Because ROUGE F1 rewards matching the reference length, every table shows the average summary length. If two settings differ by less than their 95% bootstrap confidence interval, we keep the simpler or cheaper one.
- **Metric.** ROUGE-1, ROUGE-2 and ROUGE-L (`rouge_score`, stemming on, F1 x 100). With several references the best-matching reference is kept for each dialogue, then scores are averaged over dialogues. 95% confidence intervals come from a bootstrap over dialogues (1,000 resamples, seed 42).
- **Complementary evaluation.** (a) Blind manual scoring of 30 random test dialogues by both of us on correctness, coverage and fluency (1 to 5), with the summaries of the classical system, the fine-tuned Flan-T5-base and a hidden human reference shuffled together. The scoring is only partly blind, because the style of the classical system is easy to recognise; agreement is the quadratic-weighted Cohen's kappa. (b) A faithfulness proxy: the share of names and numbers in a summary that appear in the dialogue (it misses paraphrases and is vacuous when a summary contains no name or number).
- **Cost.** Hardware, time and parameters of every run are logged in `outputs/costs.csv`.
- **Hardware and versions.** Fine-tuning and generation with transformers: Colab Tesla T4. Baselines and classical system during development: laptop CPU (12 threads). In the final test run they ran on the CPU of the Colab machine (`outputs/costs.csv` labels these rows "Tesla T4" because it records the machine's GPU). Library versions are in `requirements.txt`.

---

## 4. Results

### 4.1 Main table
**Test results (500 dialogues, 3 references each; mean with 95% bootstrap CI).** Each system was run once on the test set, after every choice was frozen (`notebooks/T7_final_test.ipynb`).

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Faithfulness | Avg. words |
|---|---|---|---|---|---|
| Lead-1 | 27.32 [26.04, 28.57] | 8.14 [7.15, 9.07] | 24.01 [22.85, 25.13] | 1.00 | 12.1 |
| Lead-2 | 32.15 [31.18, 33.09] | 9.86 [9.05, 10.74] | 25.35 [24.49, 26.17] | 1.00 | 26.2 |
| First 23 words | 32.99 [32.08, 33.91] | 10.40 [9.60, 11.25] | 26.32 [25.44, 27.10] | 1.00 | 23.0 |
| Constant summary | 29.83 [29.13, 30.55] | 4.17 [3.72, 4.62] | 22.00 [21.43, 22.58] | 1.00 | 21.0 |
| **Classical system** | **40.85 [39.70, 41.93]** | **17.33 [16.26, 18.57]** | **33.64 [32.42, 34.81]** | 1.00 | 23.9 |
| Flan-T5-base, zero-shot | 35.16 [33.95, 36.37] | 14.79 [13.69, 15.97] | 29.40 [28.20, 30.43] | 0.94 | 23.9 |
| Flan-T5-small, fine-tuned | 50.06 [48.79, 51.34] | 25.08 [23.67, 26.58] | 42.07 [40.66, 43.37] | 0.98 | 22.8 |
| **Flan-T5-base, fine-tuned (final system)** | **53.44 [52.31, 54.64]** | **28.42 [26.99, 29.89]** | **45.26 [43.86, 46.63]** | 0.97 | 22.4 |
| Qwen2.5-1.5B-Instruct, zero-shot | 35.36 [34.36, 36.42] | 13.40 [12.44, 14.41] | 29.08 [28.11, 29.97] | 0.90 | 23.4 |
| Qwen2.5-1.5B-Instruct, 3-shot | 40.39 [39.15, 41.62] | 16.85 [15.70, 18.03] | 34.08 [32.88, 35.19] | 0.93 | 17.0 |
| Qwen2.5-0.5B-Instruct, 3-shot | 35.46 [34.41, 36.52] | 13.58 [12.58, 14.56] | 28.56 [27.49, 29.59] | 0.95 | 26.2 |
| Human ceiling (each reference against the other two) | 59.61 | 34.11 | 51.84 | | |

Paired bootstrap on ROUGE-1 (difference, 95% CI):

| Comparison | Difference | 95% CI |
|---|---|---|
| Flan-T5-base final - classical | +12.59 | [11.14, 13.98] |
| Flan-T5-base final - Flan-T5-small | +3.39 | [2.26, 4.48] |
| Flan-T5-base final - Flan-T5-base zero-shot | +18.29 | [16.92, 19.67] |
| Classical - first 23 words | +7.87 | [6.66, 8.97] |
| Classical - Qwen2.5-1.5B, 3-shot | +0.47 | [-1.12, 1.93] |

- **The fine-tuned transformer is clearly the best system.** It scores higher than the classical one on 406 of the 500 dialogues (lower on 87, equal on 7).
- **The classical system and Qwen2.5-1.5B with 3 examples are tied:** the interval of their difference contains zero. The classical system was ahead on validation (+4.1); this did not hold on test.
- **Fine-tuned small model against base:** the final base system also uses 80 tokens and removes cut endings, the small one 60 tokens. On validation these two settings were worth about 0.3 ROUGE-1 to the base model, so most of the 3.4 points come from model size.
- **Longer dialogues are harder.** For the three thirds of the test set by dialogue length (up to 94 words, 95 to 150, over 150), ROUGE-1 is 57.3, 53.0 and 50.1 for the transformer and 42.5, 40.7 and 39.4 for the classical system.
- **Test and validation scores are not comparable,** because three references give more chances to match. Scored against the first test reference only, the transformer reaches ROUGE-1 45.9 (validation 49.5), Flan-T5-small 42.9 (45.6) and the classical system 34.7 (38.6), while first-23-words stays level (28.2 against 28.5). We do not know the cause of this drop.

**On validation** (table and detailed reading in appendix F), where every choice was made:
- **Fine-tuning is the large step:** about +15 ROUGE-1 over the zero-shot model and over the best baseline.
- **ROUGE-1 mostly rewards shared vocabulary and length:** one constant sentence already reaches 26.2, so we also read ROUGE-2 and score summaries by hand.
- **The classical system** is well above the baselines and below fine-tuning. Its faithfulness proxy of 1.0 only means that names and numbers are copied; its real errors are pronouns without antecedent (52 of 500 summaries), unrelated sentences put together and a detail chosen instead of the gist.
- **Decoding matters:** blocking repeated trigrams garbles the speaker tags (faithfulness proxy 0.85 against 0.96 without).
- **Prompting does not replace fine-tuning:** Qwen2.5-1.5B with 3 examples stays 15 ROUGE-1 below the fine-tuned model, which has 6 times fewer parameters.

### 4.2 Complementary evaluation
**Faithfulness proxy** (all 500 test dialogues): the share of names and numbers in a summary that also appear in its dialogue. ROUGE cannot see invented content, which is why we measure it separately.

| System | Faithfulness |
|---|---|
| Classical system | 1.00 |
| Flan-T5-small, fine-tuned | 0.98 |
| Flan-T5-base, fine-tuned | 0.97 |
| Qwen2.5-1.5B, zero-shot / 3-shot | 0.90 / 0.93 |

The classical system scores 1.00 by construction, because it copies names and numbers from the dialogue. The proxy does not see a fact given to the wrong speaker or an invented action: in test_489 the transformer writes "Kathy thinks it's terrible", which Kathy never says. We therefore also score summaries by hand.

> TO DO: blind manual scoring of 30 test dialogues by both of us (correctness, coverage, fluency), mean per system and agreement (`scripts/07b_scoring_forms.py`, then `scripts/08_score_manual_eval.py`).

### 4.3 Ablations and data-efficiency curve
**Classical system** (validation; each variant is retrained; difference = full system minus variant, paired bootstrap 95% CI; `outputs/runs/classical_ablations.csv`, `classical_sumy.csv`).

| Variant | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-1 difference |
|---|---|---|---|---|
| Full system | 38.59 | 14.90 | 31.26 | |
| Without rewriting | 32.92 | 10.68 | 26.53 | +5.67 [4.68, 6.69] |
| Without learnt word statistics (salience, language model) | 37.25 | 14.18 | 30.42 | +1.34 [0.54, 2.14] |
| With extra clause candidates (compression) | 38.02 | 14.52 | 30.83 | +0.56 [-0.02, 1.12] |
| LexRank, 2 sentences (best textbook method) | 28.46 | 7.54 | 22.74 | |
| LexRank, 2 sentences + our rewriting | 32.66 | 10.09 | 26.27 | |

- **Rewriting is the most useful component.** It is worth 5.7 ROUGE-1 in our system, and it adds about 4 points to every 2-sentence textbook method (Luhn, LSA, LexRank, TextRank, KL-Sum), which without it only equal the trivial baseline (26.5 to 28.5 ROUGE-1). These methods were designed for news, where the text is already in the third person.
- **Supervision adds as much again:** from 32.7 (LexRank with our rewriting) to 38.6.
- **Compression does not help,** so it is not in the system.

**Transformer: data-efficiency curve.** Flan-T5-base fine-tuned on 0 (zero-shot), 500, 2,000 and all 12,460 train dialogues, same recipe and decoding (validation, 500 dialogues, 1 reference; plot in `outputs/data_curve.png`).

| Train dialogues | ROUGE-1 | ROUGE-2 | ROUGE-L | Faithfulness | Avg. words | Training (T4) |
|---|---|---|---|---|---|---|
| 0 (zero-shot) | 31.00 [29.89, 32.14] | 10.86 [9.90, 11.85] | 25.61 [24.57, 26.71] | 0.96 | 24.1 | none |
| 500 | 45.52 [44.45, 46.76] | 20.16 [18.91, 21.42] | 37.47 [36.36, 38.66] | 0.97 | 23.2 | 5.3 min |
| 2,000 | 46.54 [45.33, 47.75] | 21.33 [19.99, 22.59] | 38.27 [37.04, 39.51] | 0.96 | 22.8 | 14.6 min |
| 12,460 (all) | 49.35 [48.05, 50.64] | 24.08 [22.61, 25.47] | 41.50 [40.20, 42.74] | 0.96 | 21.8 | 82.9 min |

- **Most of the gain comes from the first 500 examples.** They lift ROUGE-1 by 14.5 points, from 31.0 to 45.5. That is 79% of the full gain, with 4% of the data and 6% of the training time.
- **Returns then diminish.** Going from 500 to 2,000 adds 1.0 ROUGE-1 (intervals overlap), and from 2,000 to 12,460 a further 2.8 ROUGE-1 and 2.8 ROUGE-2 (intervals do not overlap). The extra data mainly improves wording (ROUGE-2) once the format is learnt.
- **Caveat:** the decoding was tuned on the full model and reused for the smaller runs, which may slightly favour the full model. All points use the 60-token limit (the frozen 80-token setting adds +0.28 ROUGE-1 to the full model). The best epoch by validation loss was epoch 2 for all three runs.

**Model size.** Flan-T5-small (77M parameters, 3.2 times fewer) fine-tuned with the same recipe on all of train reaches ROUGE-1/2/L 45.6 / 20.4 / 37.2, against 49.4 / 24.1 / 41.5 for Flan-T5-base with the same 60-token decoding (intervals do not overlap). It trains in 22 min instead of 83 on a T4 and summarizes 3 times faster (0.10 s against 0.29 s per dialogue). The small model loses 3.7 ROUGE-1, about as much as training the base model on 500 examples instead of all of train (section above), and it repeats itself more often (42 summaries with a repeated 4-gram, against 16). Its best epoch was the third (validation loss 1.134, barely below 1.136 at epoch 2), so it may still be under-trained.

### 4.4 Costs
Measured on Colab (Tesla T4, free tier) and on the laptop CPU; inference times are for the 500 validation dialogues with 4 beams (from `outputs/costs.csv`).

| System | Hardware | Training time | Inference (500 dialogues) | Parameters |
|---|---|---|---|---|
| Baselines (Lead-1/2, first N words, constant) | laptop CPU | none | under 1 s | none |
| Classical system | laptop CPU | 77 s (6 processes) | 18.2 s (0.04 s per dialogue) | boosted trees, 7.6 MB on disk |
| Flan-T5-base, zero-shot | Tesla T4 | none | 141.7 s (0.28 s per dialogue) | 248M |
| Flan-T5-base, fine-tuned (3 epochs, fp32) | Tesla T4 | 4,973 s (82.9 min) | 147.8 s (0.30 s per dialogue) | 248M, all trainable |
| Flan-T5-base, fine-tuned on 500 dialogues | Tesla T4 | 317 s (5.3 min) | 145.8 s (0.29 s per dialogue) | 248M, all trainable |
| Flan-T5-base, fine-tuned on 2,000 dialogues | Tesla T4 | 876 s (14.6 min) | 144.5 s (0.29 s per dialogue) | 248M, all trainable |
| Flan-T5-base, fine-tuned, frozen decoding (80 tokens) | Tesla T4 | (same model) | 172 s (0.34 s per dialogue, from the sweep) | 248M |
| Flan-T5-small, fine-tuned (3 epochs, fp32) | Tesla T4 | 1,320 s (22.0 min) | 49.3 s (0.10 s per dialogue) | 77M, all trainable |
| Qwen2.5-1.5B-Instruct, zero-shot / 3-shot (greedy) | Tesla T4 | none | 118.5 s / 165.4 s (0.24 / 0.33 s per dialogue) | 1.54B |
| Qwen2.5-0.5B-Instruct, 3-shot (greedy) | Tesla T4 | none | 109.2 s (0.22 s per dialogue) | 0.49B |

Qwen uses greedy decoding and Flan-T5 uses 4 beams, so their inference times are not directly comparable. The 3 examples make each Qwen prompt longer, which costs 40% more time than zero-shot.

**Final test run** (500 dialogues, one Colab session): classical 22.9 s (CPU), Flan-T5-base final 173.7 s, Flan-T5-base zero-shot 141.0 s, Flan-T5-small 57.9 s, Qwen2.5-1.5B 119.8 s (zero-shot) and 168.0 s (3-shot), Qwen2.5-0.5B 108.4 s. Flan-T5-small was trained again for this run with the same recipe, because its first checkpoint had not been kept.

### 4.5 Examples
Examples on validation dialogues are in appendix H.

**Test dialogues** (read after the final run; nothing was changed afterwards).

| System | Id | Output (shortened) | Comment |
|---|---|---|---|
| Flan-T5-base, final | test_127, success | "Mr. Smith tells #Person1# he went to Yale University and has a B.A. in Economics. He has worked in a bank..." | The interview is reduced to its main facts |
| Flan-T5-base, final | test_16, failure | "#Person1# and #Person2# are playing a game. #Person1# and #Person2# think it's cruel." | Only #Person2# thinks it is cruel |
| Flan-T5-base, final | test_489, failure | "...Kathy thinks it's terrible. ... Kathy thinks it's terrible." | Kathy never says this, and the sentence is repeated |
| Classical | test_319, success | "#Person1# advises #Person2# to pay the excess luggage charge." | One turn carries the main point |
| Classical | test_275, failure | "#Person1# asks #Person2# to hold #Person1#'s umbrella when #Person1# gets #Person1#'s keys out." | A detail is chosen; the offer of a lift home is missed |
| Classical | test_473, failure | "...#Person2# tells #Person1# #Person2# helped break." | A self-correction in the dialogue ("break... I mean WASH") leaves a broken sentence |

---

## 5. Strengths and weaknesses

**Classical system.**
- *Strengths:* it trains in 77 s on a laptop, takes 7.6 MB, summarizes a dialogue in about 0.05 s without a GPU, and every name and number comes from the dialogue. When one turn carries the point it is very good (test_319, "#Person1# advises #Person2# to pay the excess luggage charge"). Each output can be traced to the turns and rules that produced it.
- *Weaknesses:* it can only reuse what was said, so it never states an outcome nobody put into words (test_275: the lift home is missed and an umbrella detail is kept). Its rules break on unusual speech (test_473, "#Person2# helped break"), and pronouns can lose their referent. It needed about 25 hand-written rules that work for English only.

**Fine-tuned Flan-T5-base.**
- *Strengths:* the best scores on all three ROUGE measures; it writes natural third person and can condense several turns into one fact (test_127, a job interview reduced to degree and work experience).
- *Weaknesses:* it can state fluent things that are wrong (test_16, both speakers "think it's cruel" when only one does) or repeat a sentence (test_489). Such errors are harder to notice than broken grammar. It needs a GPU for training, is much larger (248M parameters) and gives no explanation for its choices.

**Both** score lower on long dialogues: from the shortest to the longest third of the test set, ROUGE-1 falls from 57.3 to 50.1 for the transformer and from 42.5 to 39.4 for the classical system.

**Prompted Qwen2.5-1.5B** needs no training and ties with the classical system, but it needs a GPU, shows the lowest faithfulness proxy and often ignores the speaker tags.

## 6. Conclusion
On Part A, the fine-tuned Flan-T5-base is clearly better than the classical system (ROUGE-1 53.4 against 40.9; +12.6, 95% CI [11.1, 14.0]). The classical system is still well above the best baseline (+7.9) and matches a prompted 1.5B-parameter model, at a very small cost. Our answers to the questions of the brief:
- **First to third person:** rules help a lot (+5.7 ROUGE-1 in the classical system), but the transformer learns the style from examples without any rule.
- **How much data:** 500 examples already give 79% of the gain from fine-tuning.
- **How much model:** Flan-T5-small loses 3.4 points but trains almost 4 times faster.
- **Which to use:** the transformer when quality matters and a GPU is available; the classical system when the summary must be cheap and traceable to the dialogue.

> TO DO (teammate): add the comparison of classical and transformer methods for Part B.

## 7. Who did what
- **Khadija Benhamida:** Part A (data analysis, baselines, classical system, transformer system, evaluation). Ran the training and test runs in Colab. An AI assistant wrote most of the code and drafted text; see appendix C.
- **[Teammate's name]:** Part B.

---

## Appendices

### A. Scale of the manual evaluation
Each summary gets three scores from 1 to 5, given independently by two people who do not see the system names.

| Score | Correctness | Coverage | Fluency |
|---|---|---|---|
| 5 | every statement is in the dialogue | all main points | natural English, third person |
| 3 | one small error or unsupported detail | about half of them | understandable, some errors or copied first-person text |
| 1 | main fact wrong or invented | main point missing | broken |

### B. Models, datasets and licences
- Dataset: DialogSum, `knkarthick/dialogsum`, CC BY-NC-SA 4.0 (dataset card). Chen, Y., Liu, Y., Chen, L., Zhang, Y. (2021). DialogSum: A Real-Life Scenario Dialogue Summarization Dataset. Findings of ACL.
- `google/flan-t5-base` (Hugging Face Hub), Apache 2.0 (model card, checked 20 Dec 2026). Chung, H. W. et al. (2022). Scaling Instruction-Finetuned Language Models. arXiv:2210.11416.
- `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face Hub), Apache 2.0 (model cards, checked 20 Dec 2026). Qwen Team (2024). Qwen2.5: A Party of Foundation Models; Yang, A. et al. (2024). Qwen2 Technical Report. arXiv:2407.10671.
- Classical system: Porter stemmer (`nltk`), gradient-boosted trees (`scikit-learn`), textbook summarizers for comparison (`sumy`). Kupiec, J., Pedersen, J., Chen, F. (1995). A Trainable Document Summarizer. SIGIR. Erkan, G., Radev, D. (2004). LexRank. JAIR. Carbonell, J., Goldstein, J. (1998). The Use of MMR. SIGIR. No pretrained model.
- Libraries (version tested locally, licence in the package metadata): PyTorch 2.15.0 (BSD and others; Colab uses its own build), transformers 5.27.1, datasets 5.2.0, accelerate 1.16.0, sentencepiece 0.2.3, peft 0.22.0, rouge-score 0.1.2, sumy 0.15.0, nltk 3.10.4 (Apache 2.0); pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1 (BSD); PyYAML 6.0.3, python-docx 1.2.0 (MIT); matplotlib 3.11.2 (PSF licence). Colab may use other versions.
- VADER lexicon: Hutto, C., Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.
> TO DO: add any tutorial or lab code you used, or state that there is none.

### C. Use of an AI assistant (required by the brief)
We used an AI coding assistant (Claude Code, Anthropic) during the project, as required by section 8 of the brief to declare.
- **What it did:** wrote and revised most of the code in this repository (data loading, the classical system and its rewriting rules, the ROUGE evaluation harness with confidence intervals, the baselines, the fine-tuning, prediction and decoding-sweep scripts, the Colab notebooks, the tests), drafted the evaluation protocol, the README and most of the text of this report including the analysis of the results, the strengths and weaknesses and the conclusion, read and commented examples of the outputs, and suggested the experiment plan (zero-shot, fine-tuning, data-efficiency curve, decoding tuning).
- **What it did not do:** it was not used as a system in the project (no closed API produces any summary or label); all systems run on open models that we ran ourselves. The models were run by us in Colab; the numbers in this report are copied from the output of our own runs.
- **How we checked it:** we ran the offline tests and every script, compared the outputs with the dataset (for example the split sizes, and details of generated summaries against their dialogues), and read generated summaries ourselves.
- **Khadija Benhamida:** chose the scope of Part A, ran the Colab notebooks and returned their outputs, and directed the assistant.
> TO DO (each student): add what you checked, changed or rejected, and confirm that you can explain every part of the code and of the report.

### D. Seeds and ids
- Seed 42. Test set = all 500 dialogues (`outputs/test_subset_decision.json`).

### E. How to reproduce
```
python -m venv .venv && .venv\Scripts\Activate.ps1 && pip install -r requirements.txt
python tests/test_smoke.py
python scripts/00a_explore_data.py
python scripts/00_data_analysis.py
python -m nltk.downloader vader_lexicon && python scripts/00b_opinions.py
python scripts/01_run_baselines.py            # baselines on validation
python scripts/02_run_classical.py            # classical system
python scripts/06_evaluate_all.py --split validation --ci
```
The transformer runs are in the Colab notebooks (`notebooks/`); `T7_final_test.ipynb` reproduces the final test run.

### F. Validation results
**Development results on validation (500 dialogues, 1 reference; mean with 95% bootstrap CI).** These numbers were used for every choice; they are not test results.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg. words |
|---|---|---|---|---|
| Lead-1 | 22.39 [21.25, 23.54] | 6.06 [5.26, 6.91] | 19.72 [18.72, 20.79] | 11.8 |
| Lead-2 | 28.15 [27.24, 29.17] | 7.52 [6.77, 8.29] | 21.88 [21.06, 22.78] | 25.9 |
| First 23 words | 28.46 [27.59, 29.49] | 7.66 [6.93, 8.41] | 22.56 [21.80, 23.40] | 23.0 |
| Constant summary | 26.22 [25.49, 26.95] | 2.20 [1.82, 2.57] | 18.64 [18.06, 19.22] | 21.0 |
| Flan-T5-base, zero-shot | 30.06 [28.88, 31.36] | 11.27 [10.23, 12.36] | 25.66 [24.47, 26.87] | 15.5 |
| Flan-T5-base, fine-tuned (default decoding) | 45.06 [43.91, 46.34] | 21.54 [20.16, 22.86] | 37.89 [36.60, 39.15] | 22.9 |
| Flan-T5-base, fine-tuned (tuned decoding, no n-gram blocking, 60 tokens) | 49.35 [48.05, 50.64] | 24.08 [22.61, 25.47] | 41.50 [40.20, 42.74] | 21.8 |
| Flan-T5-base, fine-tuned (same, 80 tokens) | 49.63 [48.34, 50.92] | 24.27 [22.78, 25.71] | 41.63 [40.37, 42.87] | 22.6 |
| **Flan-T5-base, final system** (same, cut endings removed) | **49.49 [48.23, 50.79]** | **24.23 [22.77, 25.68]** | **41.56 [40.29, 42.78]** | 22.2 |
| Flan-T5-small, fine-tuned (same recipe, 60 tokens) | 45.63 [44.39, 46.86] | 20.37 [19.02, 21.78] | 37.20 [35.91, 38.36] | 22.5 |
| Flan-T5-base, zero-shot, tuned decoding | 31.00 [29.89, 32.14] | 10.86 [9.90, 11.85] | 25.61 [24.57, 26.71] | 24.1 |
| Qwen2.5-1.5B-Instruct, zero-shot | 28.77 [27.76, 29.81] | 8.98 [8.25, 9.81] | 22.86 [21.99, 23.75] | 22.8 |
| Qwen2.5-1.5B-Instruct, 3-shot | 34.45 [33.17, 35.69] | 11.94 [10.81, 13.02] | 28.61 [27.50, 29.74] | 16.0 |
| Qwen2.5-0.5B-Instruct, 3-shot | 29.93 [28.95, 31.03] | 9.20 [8.43, 10.03] | 23.67 [22.76, 24.54] | 25.8 |
| **Classical system** (rewrite, rank, combine) | **38.59 [37.34, 39.84]** | **14.9 [13.73, 16.08]** | **31.26 [30.15, 32.52]** | 23.0 |
| (Reference 1, for length) | | | | 20.9 |

Word counts in this table split on spaces and count the `#Person1#` tags as words (so a reference averages 20.9 on validation and 22.9 on train). The statistics of section 1.2 do not count the tags (20.65 on train); both conventions describe the same text.

What this shows:
- **Length drives ROUGE.** Lead-1 is clearly worse only because it is short (11.8 words against about 21 for a reference); Lead-2 and first-23-words have a reference-like length and score alike (their intervals overlap).
- **ROUGE-1 mostly rewards shared vocabulary.** The constant sentence, which never reads the dialogue, reaches ROUGE-1 = 26.2, 93% of Lead-2's 28.2. Tags and function words alone explain most of it. ROUGE-2 separates much better (2.2 for the constant against 7.5 for Lead-2), so we will read ROUGE-2 and the manual evaluation more closely than ROUGE-1 when comparing real systems.
- **The bar to beat** is therefore about ROUGE-1 28.5, ROUGE-2 7.7 and ROUGE-L 22.6 (first 23 words). For reference, the extractive oracle of section 1.3 reaches ROUGE-1 33.5 with the best single turn.
- **Faithfulness** of the baselines is 1.0 because they copy dialogue text or contain no names or numbers, so the proxy says nothing about them. It matters for generated summaries.
- **Fine-tuning is the large step.** Fine-tuned Flan-T5-base gains about 15 ROUGE-1 points over the zero-shot model and over the best baseline, with non-overlapping confidence intervals, and it also scores above the extractive oracle of section 1.3 (33.5 / 16.9 / 28.4 for one turn), which fits the observation that the references are abstractive. These are development numbers (one reference).
- **Zero-shot fails on format, not on content.** On the 8 first validation dialogues the zero-shot model often drops the `#` of the tags (`Person1`), or copies a speaker's words in the first person ("#Person1#: Let's go workout..."). Fine-tuning fixes both.
- **The faithfulness proxy falls from 0.95 to 0.85 after fine-tuning with the default decoding, and a decoding setting is the likely cause.** Many outputs contain a garbled speaker tag (`#Prerson2#`, `#Porn1#`, `#Por2#`), which the proxy counts as an invented name. We counted them: 153 of 500 summaries (30.6%) with default decoding, against 24 of 500 (4.8%) once `no_repeat_ngram_size` is switched off, and the faithfulness proxy returns to 0.96. A tag such as `#Person1#` is several tokens long and appears several times in one summary, so forbidding repeated trigrams plausibly pushes the model to misspell it. We did not run a controlled test of this mechanism: the evidence is the count above and the sweep, in which only this setting changed. All 24 remaining malformed tags were then examined: every one is a tag cut at the end of a summary by the 60-token limit (`#Person`, `#P`), none is garbled inside the text (next point).
- **The 60-token limit cuts 18% of the summaries.** With the chosen decoding, 90 of 500 validation summaries reach the limit and 78 end mid-sentence ("... and the"). A speaker tag costs 5 T5 tokens, a reference averages 39 tokens and 12% of references are longer than 60 tokens; 9.3% of the train targets were also truncated at 64 tokens during fine-tuning. The cut summaries score lower (ROUGE-1 43.4 against 50.7 for the others), partly because they belong to longer dialogues. 60 was the largest limit tried in the first sweep. With 80 tokens (the frozen setting), only 8 summaries reach the limit, the summaries without final punctuation fall from 78 to 20 and the malformed tags from 24 to 3, for a small ROUGE gain (+0.28 ROUGE-1) and 25% more inference time (0.34 s against 0.28 s per dialogue).
- **Switching n-gram blocking off has a small cost:** 16 of 500 summaries now repeat a 4-word sequence (none with blocking), e.g. dev_104 "They order samosas, a plate of samosas...". The tag errors it removes are far more frequent.
- **Long inputs:** only 8 validation dialogues exceed the 512-token input limit; on them ROUGE-1 is 43.7 against 49.4 for the rest (too few to conclude).
- **Smaller beams hurt the proxy too:** with 2 beams it falls to 0.62 and with greedy search (1 beam) to 0.39, while ROUGE changes little, which is another reason not to read ROUGE alone.
- **Prompting a 6x larger decoder model does not replace fine-tuning.** Qwen2.5-1.5B with 3 examples is the best system without training (ROUGE-1 34.5, above the zero-shot Flan-T5 and the best baseline, intervals not overlapping), but it stays 15 ROUGE-1 and 12 ROUGE-2 points below the fine-tuned Flan-T5-base, which has 6 times fewer parameters. Zero-shot, it is no better than the first-23-words baseline (intervals overlap).
- **The examples mostly teach the format.** Zero-shot, Qwen uses the `#Person1#` tags in only 31 of 500 summaries despite the instruction; it writes "Person1" without `#` or generic subjects ("The woman", "The couple"). With 3 examples, 314 of 500 summaries use the tags and the summaries get shorter (16.0 words, below the reference length, which costs ROUGE recall). Its faithfulness proxy (0.91 3-shot, 0.88 zero-shot) is lower than that of every Flan-T5 run except the default-decoding one (0.85), so invented names are worth checking in the manual evaluation.
- **The 0.5B model is too small for this task:** with the same 3 examples it scores below the 1.5B model by 4.5 ROUGE-1 and often repeats itself ("Jimmy says he wants to go..." several times on dev_1).
- **The classical system is well above the baselines and below fine-tuning.** Paired bootstrap on ROUGE-1: +10.1 over the first 23 words (95% CI [8.9, 11.3]), +4.1 over Qwen2.5-1.5B with 3 examples ([2.6, 5.7]), and -10.9 against the final Flan-T5-base ([-12.3, -9.5]). It passes the ROUGE-1 of the best single-turn oracle (33.5), which is possible because it rewrites, but not its ROUGE-2 (16.9).
- **Its faithfulness proxy of 1.0 must not be over-read.** Names and numbers are copied, so the proxy cannot fail. Its real errors are others: pronouns without antecedent ("it", "that", "she", in 52 of 500 summaries), two unrelated sentences put together, and a detail chosen instead of the gist (appendix H and section 4.5).
- **Tuning on validation inflates validation scores slightly;** the unbiased numbers are the test results of section 4.1.

### G. Choice of the decoding settings
- **Decoding:** default beam search with 4 beams, no repeated trigram (`no_repeat_ngram_size=3`), at most 60 new tokens. Beams, length penalty, maximum length and no-repeat were tuned on validation only with `scripts/09_decode_sweep.py`, one setting at a time around the default (8 settings). Chosen setting: **4 beams, length penalty 1.0, 60 tokens, no n-gram blocking**. Its gain over the default is +4.3 ROUGE-1 (95% CI [3.1, 5.4]), +2.6 ROUGE-2 and +3.6 ROUGE-L, so it is not noise. Because the sweep is one-at-a-time, combinations of changed settings were not tested. 60 tokens was the largest limit tried and 18% of the summaries reached it, so a second sweep tried 60 / 80 / 100 / 128 tokens with the other settings fixed (`notebooks/T3b_length_and_size.ipynb`). 80 tokens wins on the selection metric: mean ROUGE +0.20 over 60 tokens, paired bootstrap 95% CI [+0.01, +0.41], so it is kept by our rule (barely). 100 and 128 tokens score the same as 80 (ROUGE-1 49.64 against 49.63, same average length): beyond 80 the model stops by itself. **Frozen setting for the test run: 4 beams, length penalty 1.0, at most 80 new tokens, no n-gram blocking.** As post-processing, a last sentence cut by the limit is removed (20 of 500 summaries); ROUGE does not change significantly and every summary now ends properly.

### H. Examples on validation dialogues
**Validation dialogues** (read during development).

| System | Id | Output (shortened) | Comment |
|---|---|---|---|
| Lead-2 | dev_118, success | "#Person1#: This is 911. #Person2#: Send an ambulance fast! My husband is having a heart attack!" | The purpose is stated in the first two turns |
| Lead-2 | dev_374, failure | "#Person1#: Hello, is this house keeper? #Person2#: Yes, Madam, may I help you?" | The call only starts here; the request (clean the room) comes later |
| Classical | dev_118, success | "#Person2# tells #Person1# to send an ambulance fast. #Person2# tells #Person1# #Person2#'s husband is having a heart attack." | An order and a statement are turned into reported speech |
| Classical | dev_209, success | "#Person2# stopped #Person1# for driving through a red light. #Person2# will have to write #Person1# a ticket." | Two complementary sentences chosen |
| Classical | dev_92, failure | "#Person1# tells #Person2# Anna just email to say that the managers meeting is put off..." | The real subject (worry about a silent sister) is spread over several turns; the opening topic is chosen |
| Classical | dev_349, failure | "#Person1# always takes the train. #Person2# tells #Person1# to read a book or the newspaper." | The gist (going to work in bad weather) is never said in one sentence, and an elliptical answer is read as an order |
| Flan-T5-base, final | dev_103, success | "#Person1# buys a digital camera with #Person2#'s assistance." | Abstracts the outcome of a long exchange in one sentence |
| Flan-T5-base, final | dev_435, failure | "...Mary told her she had seen John with John last night." | Mary saw #Person1# with John: a speaker is replaced by a name, and the declaration of love is missed |
| Flan-T5-base, zero-shot | dev_160, failure | "Ben is forming his own band." | One detail, no speaker tags |
| Qwen2.5-1.5B, 3-shot | dev_457, success | "#Person2# orders seafood and vegetables from #Person1#." | Correct and short |
| Qwen2.5-1.5B, 3-shot | dev_81, failure | "Jim complains more than his colleagues." | One fact, the two speakers' opinions are missing |
