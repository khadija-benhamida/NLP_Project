# Summarizing and Searching Conversations: Classical Methods vs. Pretrained Transformers

ESILV, Natural Language Processing mini-project. Team: [Student A], [Student B]. Deadline: 31 January 2027.

> HOW TO USE THIS FILE. This is the living report. Each time a step is finished, its section is filled with the real numbers and the matching box "Brief requires" is ticked. Lines starting with `>` are notes for us and are removed in the final version. Limit of the final PDF: 10 pages plus appendices, in English. Build the Word version with `python report/build_docx.py`.

## Report map and progress

| Section (brief 6.1) | Page budget | Status |
|---|---|---|
| 1. Data analysis | 1 | Drafted (Part A statistics done; opinions in the conversations still to do) |
| 2. Systems: Part A (baselines, classical, transformer) and Part B (polarity, search, setting, synthesis) | 3 | Baselines and transformer (with data-efficiency runs and the Qwen prompting comparison) written; classical and Part B not started |
| 3. Experimental setup | 1 | Protocol written (splits, selection rule, metric, extra evaluation); hardware and versions to add |
| 4. Results (Part A table, extra evaluation, Part B scores, costs, examples) | 3 | Validation: baselines, transformer, data-efficiency curve, Qwen prompting and costs done; manual evaluation, Part B and the test table to do |
| 5. Strengths and weaknesses | 1 | Not started |
| 6. Conclusion and who did what | 1 | Not started |
| Appendices: guidelines, licences, AI-use disclosure, ids and seeds, how to reproduce | no limit | Started |

---

## 1. Data analysis

> Brief requires: [x] lengths  [x] style of the references  [ ] opinions found in the conversations (after the 80 polarity labels)  [x] what makes the tasks difficult.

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
- **Topics are noisy.** There are 7,434 distinct topics in train and 1,154 in the 500 test dialogues. In the test set the 3 annotators give the same topic for only 4% of dialogues, and 3 different topics for 70%. The `topic` field is therefore a weak signal and cannot be used as ground truth in Part B.
- **Text noise.** In the sample we read, some dialogues contain tokenisation artefacts ("I ' m", "pro - duction") and some references contain typos. This affects tokenisation and word-based matching.

### 1.4 What makes the tasks difficult
- **Part A.** References are abstractive and third person while the dialogue is first and second person, so copying turns scores low and needs a pronoun rewrite. The meaning is spread over several turns, and the human references differ from each other, so ROUGE is a noisy measure and cannot detect invented facts.
- **Part B.** There is no label for opinion polarity or relevance, so we must define polarity and annotate ourselves. Everyday dialogues are mostly transactional, so many probably express no opinion (to be checked in section 1.5 after annotation). The free topic field cannot be trusted. Synthesis must give exact counts and stay faithful to the retrieved conversations.

### 1.5 Opinions found in the conversations
> TO DO after annotating the 80 dialogues: distribution of positive / negative / neutral / mixed, examples of each, hard cases (politeness, irony, stance change), and the annotator agreement (Cohen's kappa).

### 1.6 Design decisions that follow from the data
- Target 1 to 2 sentences and about 15 to 25 words per summary, with the exact cap chosen on validation.
- Convert first and second person to the speaker tags (rule-based rewrite for the classical system).
- Drop back-channel turns before ranking turns.
- Input limit of 512 tokens for the transformer: 255 of the 12,460 train inputs (2.0%) are longer and get truncated, so 98% fit.
- Do not use the `topic` field as ground truth for Part B.

---

## 2. Systems

> Brief requires: each system described component by component (preprocessing, representation, selection or generation, post-processing), detailed enough to reproduce, with the reason for each choice.

### 2.1 Part A: baselines
The brief requires at least one trivial baseline; it shows what the real systems add. We use four, all with parameters taken from the train split only, and no model:
- **Lead-1 and Lead-2:** the first one or two turns, written as `#Person1#: text`. They test the idea that the beginning of a dialogue states its purpose.
- **First N words:** the first N = 23 words of the dialogue (N is the mean train summary length, tags counted as words). It controls for length: it has the length of a real summary but no structure.
- **Constant summary:** one fixed sentence returned for every dialogue, namely the train summary with the best average unigram F1 against 500 other train summaries ("#Person2# tells #Person1# about the details of the job #Person1# is interested in and tells #Person1# how to apply for it."). It measures how much ROUGE comes from style and tag vocabulary alone, without reading the dialogue.

### 2.2 Part A: System 1, classical
> TO DO: back-channel filter, supervised turn selector (features, labels from train overlap), MMR, third-person rewrite, ablations (sumy methods, with/without rewrite, with/without filter). Say why each choice.

### 2.3 Part A: System 2, pretrained transformer
- **Model:** `google/flan-t5-base` from the Hugging Face Hub (encoder-decoder, 247.6M parameters, instruction-tuned T5; licence Apache 2.0 according to the model card, checked on 20 Dec 2026). Full fine-tuning, no adapters.
- **Input:** the prefix "Summarize the following dialogue: " followed by the raw dialogue with its `#Person1#` / `#Person2#` tags, truncated to 512 tokens (2.0% of train inputs). Target: the reference summary, at most 64 tokens. Same prefix for the zero-shot run and for fine-tuning.
- **Fine-tuning:** all 12,460 train dialogues, 3 epochs, learning rate 3e-4, batch size 16, 5% warm-up, weight decay 0.01, seed 42, fp32 on a Colab T4 (T5 is unstable in fp16 and the T4 has no native bf16). The epoch with the lowest validation loss is kept: epoch 2 (0.964; epoch 1 1.008, epoch 3 0.977). The hyperparameters were fixed in advance and not tuned.
- **Decoding:** default beam search with 4 beams, no repeated trigram (`no_repeat_ngram_size=3`), at most 60 new tokens. Beams, length penalty, maximum length and no-repeat were tuned on validation only with `scripts/09_decode_sweep.py`, one setting at a time around the default (8 settings). Chosen setting: **4 beams, length penalty 1.0, 60 tokens, no n-gram blocking**. Its gain over the default is +4.3 ROUGE-1 (95% CI [3.1, 5.4]), +2.6 ROUGE-2 and +3.6 ROUGE-L, so it is not noise. Because the sweep is one-at-a-time, combinations of changed settings were not tested. 60 tokens was the largest limit tried and 18% of the summaries reached it, so a second sweep tried 60 / 80 / 100 / 128 tokens with the other settings fixed (`notebooks/T3b_length_and_size.ipynb`). 80 tokens wins on the selection metric: mean ROUGE +0.20 over 60 tokens, paired bootstrap 95% CI [+0.01, +0.41], so it is kept by our rule (barely). 100 and 128 tokens score the same as 80 (ROUGE-1 49.64 against 49.63, same average length): beyond 80 the model stops by itself. **Frozen setting for the test run: 4 beams, length penalty 1.0, at most 80 new tokens, no n-gram blocking.**
- **Data efficiency:** the same recipe (same hyperparameters, best epoch by validation loss, frozen decoding above) on random samples of 500 and 2,000 train dialogues (seed 42; the two samples are drawn independently, so the smaller one is not necessarily inside the larger). Results in section 4.3.
- **Inference-only decoder model (no training):** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters) and, as a smaller check, `Qwen/Qwen2.5-0.5B-Instruct` (0.49B), both Apache 2.0, run locally with the model's chat template, greedy decoding, at most 60 new tokens. The system prompt (`prompts/summarize.txt`) asks for one to three third-person sentences, the speaker tags written exactly as `#Person1#` / `#Person2#`, and no fact absent from the dialogue. Zero-shot, then 3-shot: three short train dialogues drawn with seed 42 (`train_9913`, `train_1763`, `train_377`) are given as earlier user/assistant turns, the same three for every dialogue.
- **Model size:** Flan-T5-small (77M) fine-tuned with exactly the same recipe and decoding, to measure what the larger model buys (section 4.3).

### 2.4 Part B: polarity, search, setting, synthesis
The tool takes a free-text request plus an optional polarity and setting, and returns the top 10 conversations of the collection (the 1,000 validation and test dialogues), each with its Part A summary, and a synthesis. Every component was developed on train only (pipeline runs on train dialogues, polarity rule tuned on 40 labelled train dialogues, setting classifier trained on train).

- **Polarity definition** (full guidelines in appendix A). The opinion of any speaker, about the subject of the conversation or the things in it, counts; the annotator's opinion and politeness formulas do not. *Positive* or *negative* if clear opinions go only one way, *mixed* if both ways (pros and cons, or speakers who disagree), *neutral* if there is no clear opinion (transactions, information). A complaint that is fixed and thanked for stays *negative*. It becomes *mixed* only if the speaker also evaluates the result positively.
- **Polarity methods.** The same two-step design for both methods, so that the comparison isolates the scorer. (1) Each turn, with politeness formulas removed by a pattern list, gets an opinion score in [-1, 1]. The classical scorer is VADER (lexicon and rules, which handle negation and intensifiers; Hutto & Gilbert, 2014). The transformer scorer is `cardiffnlp/twitter-roberta-base-sentiment-latest` (125M parameters, 3 classes), with p(positive) - p(negative). We chose a turn-level scorer because a dialogue is longer than what these models are trained on, and because the mixed label needs to know *where* each opinion is. (2) A rule aggregates the turns: a turn is an opinion if |score| reaches a threshold; neutral if neither side has enough total strength; mixed if both sides do and the weaker is at least a given fraction of the stronger; otherwise the stronger side. The three parameters are tuned per method by grid search on the 40 train dev labels (macro-F1).
- **Third criterion: setting.** Where the conversation takes place (job interview, restaurant, hotel, medical, shopping, bank, travel and transport, housing, education, workplace, social and leisure, other). It is the first filter an analyst uses, and all the brief's example requests depend on it. DialogSum has no setting label, but every train dialogue has a free-text topic (7,187 distinct values). Ordered keyword rules turn the topic into a setting (weak label), and a TF-IDF (1-2 grams) + logistic-regression classifier learns to predict it from the dialogue text, so the collection's own topics are never used. Regularization was chosen by 3-fold cross-validation on train. Validation topics are used only as a noisy check (section 4.5).
- **Search: lexical vs semantic.** BM25 over the dialogue text (stop words removed, Porter stemming) is the lexical method. The semantic method is `sentence-transformers/all-MiniLM-L6-v2` (22.7M parameters; Reimers & Gurevych, 2019). A dialogue is cut into windows of 4 turns (stride 2) because the encoder truncates long inputs and a request often concerns one part of the conversation; a dialogue's score is that of its best window. A third method fuses the two rankings by reciprocal rank (k = 60), which has no weight to tune. We index the dialogues rather than the summaries so that search does not depend on a Part A system's errors.
- **Combining criteria.** Content ranks the collection; polarity and setting then **filter** it (an analyst who asks for negative opinions in hotels wants nothing else). The cost is that a classifier error removes a relevant conversation, and a list can be shorter than 10, which counts against precision. A *prefer* mode (matches first, then the rest) is available for comparison.
- **Synthesis: extractive and verifiable.** It is not generated by a language model. It is computed: (1) the number of conversations and their ids; (2) the most distinctive words of the returned dialogues against the collection, with the number of conversations containing each, plus the summary of the top result; (3) predicted settings and (4) predicted polarities, with exact counts; (5-6) recurring reasons, i.e. content words found in the negative (positive) opinion turns of at least two returned conversations, with their ids. Every statement is numbered and points to conversations, so it can be checked one by one. The counts are exact for the predicted labels, so their errors are the classifier's errors, which the check measures.

---

## 3. Experimental setup

> Brief requires: data used for tuning and for testing, settings, hardware, annotation guidelines.

- **Seed:** 42 for every random choice. **Test set:** all 500 test dialogues (3 references each), no subset, the same for all systems.
- **No tuning on test.** All choices (methods, prompts, thresholds, hyperparameters) are made on train and validation. The test split is run once, at the end, with a `--final` flag that the scripts require.
- **Part B development** uses train only; the search collection is validation plus test (1,000 dialogues).
- **Use of each split.** Train: learning, baseline parameters. Validation: choosing methods, prompts, thresholds, hyperparameters and decoding settings. Test: one final evaluation.
- **Model selection.** The best setting is the one with the highest mean of ROUGE-1, ROUGE-2 and ROUGE-L on validation. Validation has one reference and test has three, so only the ranking of settings is used, not the absolute scores. Because ROUGE F1 rewards matching the reference length, every table shows the average summary length. If two settings differ by less than their 95% bootstrap confidence interval, we keep the simpler or cheaper one.
- **Metric.** ROUGE-1, ROUGE-2 and ROUGE-L (`rouge_score`, stemming on, F1 x 100). With several references the best-matching reference is kept for each dialogue, then scores are averaged over dialogues. 95% confidence intervals come from a bootstrap over dialogues (1,000 resamples, seed 42).
- **Complementary evaluation.** (a) Blind manual scoring of 30 random test dialogues by both of us on correctness, coverage and fluency (1 to 5), with the summaries of all systems and a hidden human reference shuffled together; agreement is the quadratic-weighted Cohen's kappa. (b) A faithfulness proxy: the share of names and numbers in a summary that appear in the dialogue (it misses paraphrases and is vacuous when a summary contains no name or number).
- **Cost.** Hardware, time and parameters of every run are logged in `outputs/costs.csv`.
> TO DO: hardware for each run, library versions, annotation guidelines (appendix A). The full protocol is in `PROTOCOL.md`.

---

## 4. Results

> Brief requires: Part A one table systems x metrics + the extra evaluation; Part B annotator agreement, polarity scores, precision of each search method, verification of the syntheses; costs; at least one success and one failure per system.

### 4.1 Part A: main table (test, 500 dialogues, 3 references)
> TO DO (at the very end, once): rows = baselines, classical, transformer (+ extras), human ceiling; columns = ROUGE-1, ROUGE-2, ROUGE-L, average length, faithfulness. Produced by `python scripts/06_evaluate_all.py --split test --final --ci`.

**Development results on validation (500 dialogues, 1 reference; mean with 95% bootstrap CI).** These numbers are not test results and are used only to understand the metric and to set the bar for the real systems.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg. words |
|---|---|---|---|---|
| Lead-1 | 22.39 [21.25, 23.54] | 6.06 [5.26, 6.91] | 19.72 [18.72, 20.79] | 11.8 |
| Lead-2 | 28.15 [27.24, 29.17] | 7.52 [6.77, 8.29] | 21.88 [21.06, 22.78] | 25.9 |
| First 23 words | 28.46 [27.59, 29.49] | 7.66 [6.93, 8.41] | 22.56 [21.80, 23.40] | 23.0 |
| Constant summary | 26.22 [25.49, 26.95] | 2.20 [1.82, 2.57] | 18.64 [18.06, 19.22] | 21.0 |
| Flan-T5-base, zero-shot | 30.06 [28.88, 31.36] | 11.27 [10.23, 12.36] | 25.66 [24.47, 26.87] | 15.5 |
| Flan-T5-base, fine-tuned (default decoding) | 45.06 [43.91, 46.34] | 21.54 [20.16, 22.86] | 37.89 [36.60, 39.15] | 22.9 |
| Flan-T5-base, fine-tuned (tuned decoding, no n-gram blocking, 60 tokens) | 49.35 [48.05, 50.64] | 24.08 [22.61, 25.47] | 41.50 [40.20, 42.74] | 21.8 |
| Flan-T5-base, fine-tuned (same, 80 tokens: **frozen setting**) | **49.63 [48.34, 50.92]** | **24.27 [22.78, 25.71]** | **41.63 [40.37, 42.87]** | 22.6 |
| Flan-T5-small, fine-tuned (same recipe, 60 tokens) | 45.63 [44.39, 46.86] | 20.37 [19.02, 21.78] | 37.20 [35.91, 38.36] | 22.5 |
| Flan-T5-base, zero-shot, tuned decoding | 31.00 [29.89, 32.14] | 10.86 [9.90, 11.85] | 25.61 [24.57, 26.71] | 24.1 |
| Qwen2.5-1.5B-Instruct, zero-shot | 28.77 [27.76, 29.81] | 8.98 [8.25, 9.81] | 22.86 [21.99, 23.75] | 22.8 |
| Qwen2.5-1.5B-Instruct, 3-shot | 34.45 [33.17, 35.69] | 11.94 [10.81, 13.02] | 28.61 [27.50, 29.74] | 16.0 |
| Qwen2.5-0.5B-Instruct, 3-shot | 29.93 [28.95, 31.03] | 9.20 [8.43, 10.03] | 23.67 [22.76, 24.54] | 25.8 |
| (Reference 1, for length) | | | | 20.9 |

Word counts in this table split on spaces and count the `#Person1#` tags as words (so a reference averages 20.9 on validation and 22.9 on train). The statistics of section 1.2 do not count the tags (20.65 on train); both conventions describe the same text.

What this shows:
- **Length drives ROUGE.** Lead-1 is clearly worse only because it is short (11.8 words against about 21 for a reference); Lead-2 and first-23-words have a reference-like length and score alike (their intervals overlap).
- **ROUGE-1 mostly rewards shared vocabulary.** The constant sentence, which never reads the dialogue, reaches ROUGE-1 = 26.2, 93% of Lead-2's 28.2. Tags and function words alone explain most of it. ROUGE-2 separates much better (2.2 for the constant against 7.5 for Lead-2), so we will read ROUGE-2 and the manual evaluation more closely than ROUGE-1 when comparing real systems.
- **The bar to beat** is therefore about ROUGE-1 28.5, ROUGE-2 7.7 and ROUGE-L 22.6 (first 23 words). For reference, the extractive oracle of section 1.3 reaches ROUGE-1 33.5 with the best single turn.
- **Faithfulness** of the baselines is 1.0 because they copy dialogue text or contain no names or numbers, so the proxy says nothing about them. It matters for generated summaries.
- **Fine-tuning is the large step.** Fine-tuned Flan-T5-base gains about 15 ROUGE-1 points over the zero-shot model and over the best baseline, with non-overlapping confidence intervals, and it also scores above the extractive oracle of section 1.3 (33.5 / 16.9 / 28.4 for one turn), which fits the observation that the references are abstractive. These are development numbers (one reference), not the final result.
- **Zero-shot fails on format, not on content.** On the 8 first validation dialogues the zero-shot model often drops the `#` of the tags (`Person1`), or copies a speaker's words in the first person ("#Person1#: Let's go workout..."). Fine-tuning fixes both.
- **The faithfulness proxy falls from 0.95 to 0.85 after fine-tuning with the default decoding, and a decoding setting is the likely cause.** Many outputs contain a garbled speaker tag (`#Prerson2#`, `#Porn1#`, `#Por2#`), which the proxy counts as an invented name. We counted them: 153 of 500 summaries (30.6%) with default decoding, against 24 of 500 (4.8%) once `no_repeat_ngram_size` is switched off, and the faithfulness proxy returns to 0.96. A tag such as `#Person1#` is several tokens long and appears several times in one summary, so forbidding repeated trigrams plausibly pushes the model to misspell it. We did not run a controlled test of this mechanism: the evidence is the count above and the sweep, in which only this setting changed. All 24 remaining malformed tags were then examined: every one is a tag cut at the end of a summary by the 60-token limit (`#Person`, `#P`), none is garbled inside the text (next point).
- **The 60-token limit cuts 18% of the summaries.** With the chosen decoding, 90 of 500 validation summaries reach the limit and 78 end mid-sentence ("... and the"). A speaker tag costs 5 T5 tokens, a reference averages 39 tokens and 12% of references are longer than 60 tokens; 9.3% of the train targets were also truncated at 64 tokens during fine-tuning. The cut summaries score lower (ROUGE-1 43.4 against 50.7 for the others), partly because they belong to longer dialogues. 60 was the largest limit tried in the first sweep. With 80 tokens (the frozen setting), only 8 summaries reach the limit, the summaries without final punctuation fall from 78 to 20 and the malformed tags from 24 to 3, for a small ROUGE gain (+0.28 ROUGE-1) and 25% more inference time (0.34 s against 0.28 s per dialogue).
- **Switching n-gram blocking off has a small cost:** 16 of 500 summaries now repeat a 4-word sequence (none with blocking), e.g. dev_104 "They order samosas, a plate of samosas...". The tag errors it removes are far more frequent.
- **Long inputs:** only 8 validation dialogues exceed the 512-token input limit; on them ROUGE-1 is 43.7 against 49.4 for the rest (too few to conclude).
- **Smaller beams hurt the proxy too:** with 2 beams it falls to 0.62 and with greedy search (1 beam) to 0.39, while ROUGE changes little, which is another reason not to read ROUGE alone.
- **Prompting a 6x larger decoder model does not replace fine-tuning.** Qwen2.5-1.5B with 3 examples is the best system without training (ROUGE-1 34.5, above the zero-shot Flan-T5 and the best baseline, intervals not overlapping), but it stays 15 ROUGE-1 and 12 ROUGE-2 points below the fine-tuned Flan-T5-base, which has 6 times fewer parameters. Zero-shot, it is no better than the first-23-words baseline (intervals overlap).
- **The examples mostly teach the format.** Zero-shot, Qwen uses the `#Person1#` tags in only 31 of 500 summaries despite the instruction; it writes "Person1" without `#` or generic subjects ("The woman", "The couple"). With 3 examples, 314 of 500 summaries use the tags and the summaries get shorter (16.0 words, below the reference length, which costs ROUGE recall). Its faithfulness proxy (0.91 3-shot, 0.88 zero-shot) is lower than that of every Flan-T5 run except the default-decoding one (0.85), so invented names are worth checking in the manual evaluation.
- **The 0.5B model is too small for this task:** with the same 3 examples it scores below the 1.5B model by 4.5 ROUGE-1 and often repeats itself ("Jimmy says he wants to go..." several times on dev_1).
- **Tuning on validation inflates validation scores slightly;** the final, unbiased number is the one on the test set.

### 4.2 Part A: complementary evaluation
> TO DO: blind manual scoring of 20-30 test dialogues by both of us (correctness, coverage, fluency), agreement; faithfulness check (names and numbers found in the dialogue).

### 4.3 Part A: ablations and data-efficiency curve
Flan-T5-base fine-tuned on 0 (zero-shot), 500, 2,000 and all 12,460 train dialogues, same recipe and decoding (validation, 500 dialogues, 1 reference; `outputs/data_curve.md`, plot in `outputs/data_curve.png`).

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

### 4.4 Part B: polarity
> TO DO: Cohen's kappa on 30 double-labelled dialogues, how disagreements were resolved, accuracy, macro-F1 and confusion matrix of each method on 80 labelled dialogues.

### 4.5 Part B: search
> TO DO: at least 6 requests (written before looking at results); P@5 and P@10 per request and method.

### 4.6 Part B: synthesis check
> TO DO: for each request, whether every statement is supported and whether the counts are correct; errors found.

### 4.7 Costs
Measured on Colab (Tesla T4, free tier) and on the laptop CPU; inference times are for the 500 validation dialogues with 4 beams (from `outputs/costs.csv`).

| System | Hardware | Training time | Inference (500 dialogues) | Parameters |
|---|---|---|---|---|
| Baselines (Lead-1/2, first N words, constant) | laptop CPU | none | under 1 s | none |
| Flan-T5-base, zero-shot | Tesla T4 | none | 141.7 s (0.28 s per dialogue) | 248M |
| Flan-T5-base, fine-tuned (3 epochs, fp32) | Tesla T4 | 4,973 s (82.9 min) | 147.8 s (0.30 s per dialogue) | 248M, all trainable |
| Flan-T5-base, fine-tuned on 500 dialogues | Tesla T4 | 317 s (5.3 min) | 145.8 s (0.29 s per dialogue) | 248M, all trainable |
| Flan-T5-base, fine-tuned on 2,000 dialogues | Tesla T4 | 876 s (14.6 min) | 144.5 s (0.29 s per dialogue) | 248M, all trainable |
| Flan-T5-base, fine-tuned, frozen decoding (80 tokens) | Tesla T4 | (same model) | 172 s (0.34 s per dialogue, from the sweep) | 248M |
| Flan-T5-small, fine-tuned (3 epochs, fp32) | Tesla T4 | 1,320 s (22.0 min) | 49.3 s (0.10 s per dialogue) | 77M, all trainable |
| Qwen2.5-1.5B-Instruct, zero-shot / 3-shot (greedy) | Tesla T4 | none | 118.5 s / 165.4 s (0.24 / 0.33 s per dialogue) | 1.54B |
| Qwen2.5-0.5B-Instruct, 3-shot (greedy) | Tesla T4 | none | 109.2 s (0.22 s per dialogue) | 0.49B |

Qwen uses greedy decoding and Flan-T5 uses 4 beams, so their inference times are not directly comparable. The 3 examples make each Qwen prompt longer, which costs 40% more time than zero-shot.

> TO DO: the classical system and the final test-set inference.

### 4.8 Examples
> TO DO: at least one success and one failure per system, with the dialogue id and an explanation.

---

## 5. Strengths and weaknesses
> TO DO: per method, illustrated with our own results and examples.

## 6. Conclusion
> TO DO: classical vs transformer across both parts (quality, cost, faithfulness, effort).

## 7. Who did what
> TO DO: one short paragraph per student.

---

## Appendices

### A. Annotation guidelines
> TO DO: copy from the guidelines file once final.

### B. Models, datasets and licences
- Dataset: DialogSum, `knkarthick/dialogsum`, CC BY-NC-SA 4.0 (dataset card). Chen, Y., Liu, Y., Chen, L., Zhang, Y. (2021). DialogSum: A Real-Life Scenario Dialogue Summarization Dataset. Findings of ACL.
- `google/flan-t5-base` (Hugging Face Hub), Apache 2.0 (model card, checked 20 Dec 2026). Chung, H. W. et al. (2022). Scaling Instruction-Finetuned Language Models. arXiv:2210.11416.
- `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face Hub), Apache 2.0 (model cards, checked 20 Dec 2026). Qwen Team (2024). Qwen2.5: A Party of Foundation Models; Yang, A. et al. (2024). Qwen2 Technical Report. arXiv:2407.10671.
- `cardiffnlp/twitter-roberta-base-sentiment-latest` (Hugging Face Hub), CC BY 4.0 (model card, checked 20 Dec 2026). Loureiro, D. et al. (2022). TimeLMs: Diachronic Language Models from Twitter. ACL System Demonstrations.
- `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face Hub), Apache 2.0 (model card, checked 20 Dec 2026). Reimers, N., Gurevych, I. (2019). Sentence-BERT. EMNLP.
- VADER (`vaderSentiment`): Hutto, C., Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM. BM25 (`rank_bm25`): Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
> TO DO: the classical system's libraries and models, every library (with versions and licences) and tutorial used.

### C. Use of an AI assistant (required by the brief)
We used an AI coding assistant (Claude Code, Anthropic) during the project, as required by section 8 of the brief to declare.
- **What it did:** wrote and revised most of the code in this repository (data loading, the ROUGE evaluation harness with confidence intervals, the baselines, the fine-tuning, prediction and decoding-sweep scripts, the Colab notebooks, the tests), drafted `PROTOCOL.md`, the README and the structure and first drafts of this report, and suggested the experiment plan (zero-shot, fine-tuning, data-efficiency curve, decoding tuning).
- **What it did not do:** it was not used as a system in the project (no closed API produces any summary or label); all systems run on open models that we ran ourselves. The models were run by us in Colab; the numbers in this report are copied from the output of our own runs.
- **How we checked it:** we ran the offline tests and every script, compared the outputs with the dataset (for example the split sizes, and details of generated summaries against their dialogues), and read generated summaries ourselves.
> TO DO (each student): add what you personally wrote, changed or rejected, and confirm that you can explain every part of the code and of the report.

### D. Seeds and ids
- Seed 42. Test set = all 500 dialogues (`outputs/test_subset_decision.json`).

### E. How to reproduce
```
python -m venv .venv && .venv\Scripts\Activate.ps1 && pip install -r requirements.txt
python tests/test_smoke.py
python scripts/00a_explore_data.py
python scripts/00_data_analysis.py
python scripts/01_run_baselines.py            # baselines on validation
python scripts/06_evaluate_all.py --split validation --ci
```
