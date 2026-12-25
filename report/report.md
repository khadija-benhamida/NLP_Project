# Summarizing Conversations: Classical Methods vs. a Pretrained Transformer

ESILV, Natural Language Processing mini-project. Team: Khadija Benhamida (Part A), Tasnime Boujjou (Part B). January 2027.

## 1. Data analysis

We use `knkarthick/dialogsum` (Chen et al., 2021; CC BY-NC-SA 4.0): short conversations with speakers written `#Person1#` and `#Person2#`, each with a human summary and a free-text topic. The 1,500 test rows are 500 dialogues with 3 references each, so we group them and evaluate per dialogue.

| Statistic (speaker tags not counted as words) | train | validation | test |
|---|---|---|---|
| Dialogues / references per dialogue | 12,460 / 1 | 500 / 1 | 500 / 3 |
| Words per dialogue (mean / median / max) | 121 / 107 / 952 | 120 / 107 / 459 | 125 / 110 / 726 |
| Turns per dialogue (mean) | 9.5 | 9.4 | 9.7 |
| Words per summary (mean) | 20.7 | 18.7 | 17.0 |
| Summaries starting with a speaker tag | 72% | 75% | 71% |
| Summary words / word pairs absent from the dialogue | 32% / 70% | 33% / 72% | 35% / 77% |

- **Style of the references.** Third person, present tense, one or two sentences, usually starting with a speaker tag ("#Person1# tells...", "wants", "asks").
- **References are abstractive.** Choosing the best single turn with the help of the reference reaches only ROUGE-1/2/L 33.5 / 16.9 / 28.4 on validation, so copying turns cannot be enough.
- **Humans disagree.** Each test reference scored against the other two gives 59.6 / 34.1 / 51.8. No system should be expected to approach 100.
- **Opinions are frequent but mild.** With the VADER lexicon (a turn counts when its score is at least 0.5 in absolute value), 60% of train dialogues have only positive turns, 6% only negative, 19% both and 15% neither. Removing "thank you" formulas changes this by less than 2 points. A lexicon misses irony, so this is a rough picture.
- **Topics are noisy.** The 3 annotators give the same topic for only 4% of test dialogues, so we do not use this field.

**What makes the task difficult:** the dialogue is in the first and second person and the summary in the third; the main point is often spread over several turns; and ROUGE cannot detect invented facts. **Consequences for our design:** one or two sentences of about 15 to 25 words, a rewriting step in the classical system, removal of very short turns ("Yes.", "Thank you."), and a 512-token input limit, which covers 98% of train dialogues.

## 2. Systems

### 2.1 Baselines
Four baselines without any model: **Lead-1** and **Lead-2** (the first one or two turns), **First 23 words** (the mean length of a train summary), and a **constant summary**, one train sentence returned for every dialogue. The last one shows how much ROUGE comes from style alone.

### 2.2 System 1: classical
Only techniques that predate pretrained transformers: hand-written rules, TF-IDF, graph centrality, n-gram counts and decision trees. The idea is rewrite, rank, combine (`src/dsproj/rewrite.py`, `classical.py`).

- **1. Segmentation.** Turns are split into sentences, because a turn is often as long as a whole summary. Greetings, fillers and names used to call someone are removed. Every sentence is a candidate. Shorter candidates cut at clause boundaries were tried and dropped (section 4.3).
- **2. Rewriting, before ranking.** The references are in the third person and the dialogue is not, so about 25 ordered rules turn each candidate into reported speech according to its dialogue act: request ("Could you open...?" -> "#Person1# asks #Person2# to open..."), yes/no and wh-question (the inversion is undone and the verb agreed: "Did you buy it?" -> "asks #Person2# if #Person2# bought it"), suggestion, advice, order, wish, opinion, statement. Pronouns become speaker tags. A "we" excludes the listener when it addresses "you" ("we will miss you") or when the speaker serves a customer ("Can I help you, sir?"). Rewriting comes first so that the ranker scores exactly the text that will be shown.
- **3. Ranking.** Supervised extraction in the spirit of Kupiec et al. (1995): gradient-boosted decision trees predict the ROUGE (mean of 1/2/L) of each candidate from 28 features we designed: position, dialogue act, speaker, length, digits and capitals, vague pronouns, type of the reply, similarity to the TF-IDF centroid, LexRank centrality, word salience (how often a dialogue word is kept in train summaries) and a bigram language model of train summaries. We predict a score rather than a yes/no label because several turns are partly useful.
- **4. Combination.** A second boosted model scores whole summaries: each of the 8 best candidates alone, and every ordered pair of them. It learns length, redundancy and the choice between one and two sentences together, where MMR (Carbonell & Goldstein, 1998) needs hand-set weights. It beats all 9 MMR settings on validation (mean ROUGE 28.3 against 27.2 for the best one), so our selection rule keeps it. For readability, a statement without a verb ("Usually, but not in bad weather") is never chosen if there is an alternative, a statement about "it" or "that" without context gets a malus of 0.02, and two sentences with the same beginning are joined with "and".
- **Training without leakage.** 35% of train gives the word statistics. The other 65% trains the ranker and the combiner by 3-fold cross-fitting: each dialogue is scored by a ranker that has not seen it, and the 3 models of each step are averaged at prediction time. Our first version used one fixed split; its mean ROUGE changed from 26.8 to 27.9 with the random seed alone (4 seeds, mean 27.4). Cross-fitting gives 27.9 to 28.3 (mean 28.1), so it is both better and more stable. Validation is used to choose the combination step and to read errors while writing the rules.

### 2.3 System 2: pretrained transformer
- **Model:** `google/flan-t5-base` (247.6M parameters, Apache 2.0). Summarization maps a text to a new text, which suits an encoder-decoder. Flan-T5 also works without training, which gives a fair zero-shot comparison, and this size fits a free Colab T4.
- **Input and target:** "Summarize the following dialogue: " followed by the raw dialogue with its tags, cut at 512 tokens; the target is the reference, at most 64 tokens.
- **Fine-tuning:** all weights (the model is small enough not to need LoRA), 12,460 dialogues, 3 epochs, learning rate 3e-4, batch size 16, 5% warm-up, weight decay 0.01. We use fp32 because T5 is unstable in fp16. These values were fixed in advance; the epoch with the lowest validation loss is kept (epoch 2).
- **Generation:** 4 beams, length penalty 1.0, at most 80 new tokens, no n-gram blocking. Chosen on validation (appendix G). Blocking repeated trigrams, a common default, garbled the speaker tags in 31% of summaries, probably because a tag is made of several tokens and must be repeated.
- **Post-processing:** a last sentence cut by the token limit is removed.
- **Comparison systems:** Flan-T5-base without training; Flan-T5-small (77M) with the same training recipe and a 60-token limit; Qwen2.5-1.5B-Instruct with 0 and 3 train examples in the prompt, and Qwen2.5-0.5B-Instruct with 3 (greedy decoding, prompt in `prompts/summarize.txt`).

## 3. Experimental setup
- **Use of the splits.** Train for learning, validation for every choice, test only at the end. The test set was used once per system, after all settings were frozen, and nothing was changed afterwards.
- **Test data.** All 500 test dialogues with their 3 references, the same for all systems. Seed 42 everywhere.
- **Metrics.** ROUGE-1, ROUGE-2 and ROUGE-L (F1 x 100, stemming). For each dialogue we keep the best-matching reference. The 95% confidence intervals (CI) come from a bootstrap over dialogues (1,000 samples); two systems are compared with a paired bootstrap.
- **Complementary metric: faithfulness.** The share of names and numbers of a summary that also appear in the dialogue. We chose it because ROUGE does not see invented content.
- **Selection rule.** The setting with the best mean of the three ROUGE scores on validation; if the difference is not significant, the simpler one.
- **Hardware.** Transformers on a Colab Tesla T4, classical system on a laptop CPU.

## 4. Results

### 4.1 Main results
**Test set, 500 dialogues, 3 references, with 95% CI:**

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
| Human references | 59.61 | 34.11 | 51.84 | | |

Paired differences in ROUGE-1:

| Comparison | Difference | 95% CI |
|---|---|---|
| Flan-T5-base final - classical | +12.59 | [11.14, 13.98] |
| Flan-T5-base final - Flan-T5-small | +3.39 | [2.26, 4.48] |
| Flan-T5-base final - Flan-T5-base zero-shot | +18.29 | [16.92, 19.67] |
| Classical - first 23 words | +7.87 | [6.66, 8.97] |
| Classical - Qwen2.5-1.5B, 3-shot | +0.47 | [-1.12, 1.93] |

- **The fine-tuned transformer is clearly the best system.** It scores higher than the classical one on 406 of the 500 dialogues.
- **The classical system beats every baseline** and is level with Qwen2.5-1.5B with 3 examples: the interval of the difference contains zero.
- **ROUGE-1 partly rewards style.** The constant sentence, which never reads the dialogue, gets 29.8. ROUGE-2 separates systems better (4.2 for this sentence).
- **Long dialogues are harder.** From the shortest to the longest third of the test set, ROUGE-1 falls from 57.3 to 50.1 (transformer) and from 42.5 to 39.4 (classical).
- **Validation scores (appendix F) are not comparable with test scores,** because test has 3 references. Against the first test reference only, the transformer gets 45.9 (validation 49.5) and the classical system 34.7 (38.6). We do not know the cause of this drop.

### 4.2 Complementary evaluation: faithfulness
The faithfulness column shows that Qwen invents the most names and numbers (0.90 without examples, 0.93 with 3). Fine-tuned Flan-T5-base is at 0.97. The classical system gets 1.00 by construction, since it copies them from the dialogue. The metric has a limit: it does not see a fact given to the wrong speaker, or an invented opinion such as "Kathy thinks it's terrible" (test_489, section 4.5).

### 4.3 What each component brings
**Classical system** (validation; each variant is retrained):

| Variant | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-1 difference |
|---|---|---|---|---|
| Full system | 38.59 | 14.90 | 31.26 | |
| Without rewriting | 32.92 | 10.68 | 26.53 | +5.67 [4.68, 6.69] |
| Without learnt word statistics (salience, language model) | 37.25 | 14.18 | 30.42 | +1.34 [0.54, 2.14] |
| With extra clause candidates (compression) | 38.02 | 14.52 | 30.83 | +0.56 [-0.02, 1.12] |
| LexRank, 2 sentences (best textbook method) | 28.46 | 7.54 | 22.74 | |
| LexRank, 2 sentences + our rewriting | 32.66 | 10.09 | 26.27 | |

- **Rewriting is the most useful step** (+5.7). It also adds about 4 points to the textbook methods, which were designed for news already written in the third person.
- **Learning what to select adds as much again:** from 32.7 (LexRank with our rewriting) to 38.6.
- **Cutting sentences into clauses does not help,** so it is not in the system.

**Transformer: how much data and how large a model?** On validation, ROUGE-1 is 31.0 without training, 45.5 with 500 examples, 46.5 with 2,000 and 49.4 with all 12,460 (appendix A). The first 500 examples bring 79% of the gain, with 5 minutes of training instead of 83. On test, the 77M model loses 3.4 points against the 248M one, and trains almost 4 times faster.

### 4.4 Costs

| System | Hardware | Training | Inference per dialogue (test) | Size |
|---|---|---|---|---|
| Baselines | CPU | none | under 0.01 s | none |
| Classical | CPU | 77 s | 0.05 s | 7.6 MB of decision trees |
| Flan-T5-base, zero-shot | Tesla T4 | none | 0.28 s | 248M parameters |
| Flan-T5-small, fine-tuned | Tesla T4 | 22 min | 0.12 s | 77M, all trained |
| Flan-T5-base, fine-tuned | Tesla T4 | 83 min | 0.35 s | 248M, all trained |
| Qwen2.5-1.5B, 0 / 3 examples | Tesla T4 | none | 0.24 / 0.34 s | 1.54B |
| Qwen2.5-0.5B, 3 examples | Tesla T4 | none | 0.22 s | 0.49B |

### 4.5 Examples
Test dialogues; examples for the other systems are in appendix H.

| System | Id | Output (shortened) | Comment |
|---|---|---|---|
| Flan-T5-base, final | test_127, success | "Mr. Smith tells #Person1# he went to Yale University and has a B.A. in Economics. He has worked in a bank..." | The interview is reduced to its main facts |
| Flan-T5-base, final | test_16, failure | "#Person1# and #Person2# are playing a game. #Person1# and #Person2# think it's cruel." | Only #Person2# thinks it is cruel |
| Flan-T5-base, final | test_489, failure | "...Kathy thinks it's terrible. ... Kathy thinks it's terrible." | Kathy never says this, and the sentence is repeated |
| Classical | test_319, success | "#Person1# advises #Person2# to pay the excess luggage charge." | One turn carries the main point |
| Classical | test_275, failure | "#Person1# asks #Person2# to hold #Person1#'s umbrella when #Person1# gets #Person1#'s keys out." | A detail is chosen; the offer of a lift home is missed |
| Classical | test_473, failure | "...#Person2# tells #Person1# #Person2# helped break." | A self-correction in the dialogue ("break... I mean WASH") leaves a broken sentence |

> Part B results (Tasnime Boujjou) go here.

## 5. Strengths and weaknesses
**Classical system.** It is fast, needs no GPU, and each output can be traced to the turns and rules that produced it. It works well when one turn carries the main point (test_319). It fails when nobody states the outcome in words: in test_275 it keeps the umbrella and misses the lift home. Its rules also break on hesitations (test_473), and pronouns can lose their referent ("it", "that", "she" in 52 of 500 validation summaries). The rules work for English only.

**Fine-tuned Flan-T5-base.** It writes natural sentences and merges several turns into one fact (test_127). Its errors are more dangerous because they read well: it gives both speakers an opinion that only one has (test_16), or invents one (test_489). It needs a GPU for training and does not explain its choices.

**Prompted Qwen.** It needs no training, but it often ignores the requested speaker tags (205 of 500 summaries contain none, even with 3 examples) and has the lowest faithfulness.

## 6. Conclusion
The fine-tuned transformer gives clearly better summaries than the classical system (ROUGE-1 53.4 against 40.9), because it can rephrase and combine information while the classical system can only reuse sentences. The classical system remains 7.9 points above the best baseline and equals a prompted model of 1.5 billion parameters, for 77 seconds of training on a laptop. Rules can bridge part of the gap between first and third person, but the transformer learns this from examples: 500 are enough for most of the gain. We would use the transformer when quality matters, and the classical system when cost and traceability matter. In both cases ROUGE alone is not enough, since it does not show who said what.

> Comparison for Part B (Tasnime Boujjou) goes here.

## 7. Who did what
- **Khadija Benhamida:** Part A, summarization (classical system, transformer system, evaluation).
- **Tasnime Boujjou:** Part B, search and synthesis.

The use of an AI assistant is described in appendix C.

---

## Appendices

### A. Data-efficiency curve, model size and detailed costs
Flan-T5-base on validation (500 dialogues, 1 reference), same recipe, 60-token limit; plot in `outputs/data_curve.png`. The samples of 500 and 2,000 are drawn independently with seed 42.

| Train dialogues | ROUGE-1 | ROUGE-2 | ROUGE-L | Faithfulness | Avg. words | Training (T4) |
|---|---|---|---|---|---|---|
| 0 (zero-shot) | 31.00 [29.89, 32.14] | 10.86 [9.90, 11.85] | 25.61 [24.57, 26.71] | 0.96 | 24.1 | none |
| 500 | 45.52 [44.45, 46.76] | 20.16 [18.91, 21.42] | 37.47 [36.36, 38.66] | 0.97 | 23.2 | 5.3 min |
| 2,000 | 46.54 [45.33, 47.75] | 21.33 [19.99, 22.59] | 38.27 [37.04, 39.51] | 0.96 | 22.8 | 14.6 min |
| 12,460 (all) | 49.35 [48.05, 50.64] | 24.08 [22.61, 25.47] | 41.50 [40.20, 42.74] | 0.96 | 21.8 | 82.9 min |

**Model size.** Flan-T5-small (77M parameters, 3.2 times fewer) fine-tuned with the same recipe on all of train reaches ROUGE-1/2/L 45.6 / 20.4 / 37.2, against 49.4 / 24.1 / 41.5 for Flan-T5-base with the same 60-token decoding (intervals do not overlap). It trains in 22 min instead of 83 on a T4 and summarizes 3 times faster (0.10 s against 0.29 s per dialogue). The small model loses 3.7 ROUGE-1, about as much as training the base model on 500 examples instead of all of train (table above), and it repeats itself more often (42 summaries with a repeated 4-gram, against 16). Its best epoch was the third (validation loss 1.134, barely below 1.136 at epoch 2), so it may still be under-trained.

Development costs, for the 500 validation dialogues (`outputs/costs.csv`). Qwen uses greedy decoding and Flan-T5 uses 4 beams, so their times are not directly comparable.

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

For the final test run, the classical system ran on the CPU of the Colab machine; `costs.csv` labels it "Tesla T4" because it records the GPU of the machine. Flan-T5-small was trained again with the same recipe, because its first checkpoint had not been kept.

### B. Models, datasets and licences
- Dataset: DialogSum, `knkarthick/dialogsum`, CC BY-NC-SA 4.0 (dataset card). Chen, Y., Liu, Y., Chen, L., Zhang, Y. (2021). DialogSum: A Real-Life Scenario Dialogue Summarization Dataset. Findings of ACL.
- `google/flan-t5-base` (Hugging Face Hub), Apache 2.0 (model card, checked 20 Dec 2026). Chung, H. W. et al. (2022). Scaling Instruction-Finetuned Language Models. arXiv:2210.11416.
- `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face Hub), Apache 2.0 (model cards, checked 20 Dec 2026). Qwen Team (2024). Qwen2.5: A Party of Foundation Models; Yang, A. et al. (2024). Qwen2 Technical Report. arXiv:2407.10671.
- Classical system: Porter stemmer (`nltk`), gradient-boosted trees (`scikit-learn`), textbook summarizers for comparison (`sumy`). Kupiec, J., Pedersen, J., Chen, F. (1995). A Trainable Document Summarizer. SIGIR. Erkan, G., Radev, D. (2004). LexRank. JAIR. Carbonell, J., Goldstein, J. (1998). The Use of MMR. SIGIR. No pretrained model.
- Libraries (version tested locally, licence in the package metadata): PyTorch 2.15.0 (BSD and others; Colab uses its own build), transformers 5.27.1, datasets 5.2.0, accelerate 1.16.0, sentencepiece 0.2.3, peft 0.22.0, rouge-score 0.1.2, sumy 0.15.0, nltk 3.10.4 (Apache 2.0); pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1 (BSD); PyYAML 6.0.3, python-docx 1.2.0 (MIT); matplotlib 3.11.2 (PSF licence). Colab may use other versions.
- VADER lexicon: Hutto, C., Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.

### C. Use of an AI assistant
As section 8 of the brief asks, we declare that we used an AI coding assistant (Claude Code, Anthropic) for Part A.
- **Our part:** we chose the scope and direction of the work, ran the training runs and the final test in our own Colab account, and reviewed the results.
- **The assistant's part:** it wrote most of the code, notebooks and tests, suggested experiments, helped analyse the outputs and drafted most of the report text.
- **The systems and results:** the assistant is not one of the systems and produced none of the summaries or scores. These come from open models and our classical method, run on our laptop or in Colab.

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

Word counts in this table split on spaces and count the `#Person1#` tags as words (so a reference averages 20.9 on validation and 22.9 on train). The statistics of section 1 do not count the tags (20.65 on train); both conventions describe the same text.

What this shows:
- **Length drives ROUGE.** Lead-1 is clearly worse only because it is short (11.8 words against about 21 for a reference); Lead-2 and first-23-words have a reference-like length and score alike (their intervals overlap).
- **ROUGE-1 mostly rewards shared vocabulary.** The constant sentence, which never reads the dialogue, reaches ROUGE-1 = 26.2, 93% of Lead-2's 28.2. Tags and function words alone explain most of it. ROUGE-2 separates much better (2.2 for the constant against 7.5 for Lead-2), so we read ROUGE-2 more closely than ROUGE-1 when comparing real systems.
- **The bar to beat** is therefore about ROUGE-1 28.5, ROUGE-2 7.7 and ROUGE-L 22.6 (first 23 words). For reference, the extractive oracle of section 1 reaches ROUGE-1 33.5 with the best single turn.
- **Faithfulness** of the baselines is 1.0 because they copy dialogue text or contain no names or numbers, so the proxy says nothing about them. It matters for generated summaries.
- **Fine-tuning is the large step.** Fine-tuned Flan-T5-base gains about 15 ROUGE-1 points over the zero-shot model and over the best baseline, with non-overlapping confidence intervals, and it also scores above the extractive oracle of section 1 (33.5 / 16.9 / 28.4 for one turn), which fits the observation that the references are abstractive. These are development numbers (one reference).
- **Zero-shot fails on format, not on content.** On the 8 first validation dialogues the zero-shot model often drops the `#` of the tags (`Person1`), or copies a speaker's words in the first person ("#Person1#: Let's go workout..."). Fine-tuning fixes both.
- **The faithfulness proxy falls from 0.95 to 0.85 after fine-tuning with the default decoding, and a decoding setting is the likely cause.** Many outputs contain a garbled speaker tag (`#Prerson2#`, `#Porn1#`, `#Por2#`), which the proxy counts as an invented name. We counted them: 153 of 500 summaries (30.6%) with default decoding, against 24 of 500 (4.8%) once `no_repeat_ngram_size` is switched off, and the faithfulness proxy returns to 0.96. A tag such as `#Person1#` is several tokens long and appears several times in one summary, so forbidding repeated trigrams plausibly pushes the model to misspell it. We did not run a controlled test of this mechanism: the evidence is the count above and the sweep, in which only this setting changed. All 24 remaining malformed tags were then examined: every one is a tag cut at the end of a summary by the 60-token limit (`#Person`, `#P`), none is garbled inside the text (next point).
- **The 60-token limit cuts 18% of the summaries.** With the chosen decoding, 90 of 500 validation summaries reach the limit and 78 end mid-sentence ("... and the"). A speaker tag costs 5 T5 tokens, a reference averages 39 tokens and 12% of references are longer than 60 tokens; 9.3% of the train targets were also truncated at 64 tokens during fine-tuning. The cut summaries score lower (ROUGE-1 43.4 against 50.7 for the others), partly because they belong to longer dialogues. 60 was the largest limit tried in the first sweep. With 80 tokens (the frozen setting), only 8 summaries reach the limit, the summaries without final punctuation fall from 78 to 20 and the malformed tags from 24 to 3, for a small ROUGE gain (+0.28 ROUGE-1) and 25% more inference time (0.34 s against 0.28 s per dialogue).
- **Switching n-gram blocking off has a small cost:** 16 of 500 summaries now repeat a 4-word sequence (none with blocking), e.g. dev_104 "They order samosas, a plate of samosas...". The tag errors it removes are far more frequent.
- **Long inputs:** only 8 validation dialogues exceed the 512-token input limit; on them ROUGE-1 is 43.7 against 49.4 for the rest (too few to conclude).
- **Smaller beams hurt the proxy too:** with 2 beams it falls to 0.62 and with greedy search (1 beam) to 0.39, while ROUGE changes little, which is another reason not to read ROUGE alone.
- **Prompting a 6x larger decoder model does not replace fine-tuning.** Qwen2.5-1.5B with 3 examples is the best system without training (ROUGE-1 34.5, above the zero-shot Flan-T5 and the best baseline, intervals not overlapping), but it stays 15 ROUGE-1 and 12 ROUGE-2 points below the fine-tuned Flan-T5-base, which has 6 times fewer parameters. Zero-shot, it is no better than the first-23-words baseline (intervals overlap).
- **The examples mostly teach the format.** Zero-shot, Qwen uses the `#Person1#` tags in only 31 of 500 summaries despite the instruction; it writes "Person1" without `#` or generic subjects ("The woman", "The couple"). With 3 examples, 314 of 500 summaries use the tags and the summaries get shorter (16.0 words, below the reference length, which costs ROUGE recall). Its faithfulness proxy (0.91 3-shot, 0.88 zero-shot) is lower than that of every Flan-T5 run except the default-decoding one (0.85).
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
