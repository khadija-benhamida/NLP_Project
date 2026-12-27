# Summarizing and Searching Conversations

ESILV, Natural Language Processing mini-project. Team: Khadija Benhamida (Part A), Tasnime Boujjou (Part B). January 2027.

<!-- tiles -->
| 53.4 | 40.9 | 33.0 |
|---|---|---|
| Fine-tuned transformer | Our classical system | Best simple baseline |

*ROUGE-1 on the 500 test dialogues. Human summaries compared with each other reach 59.6.*

## 1. The data

We use DialogSum (`knkarthick/dialogsum`, Chen et al., 2021): short everyday conversations between `#Person1#` and `#Person2#`, each with a summary written by a human and a free-text topic. The test file has 1,500 rows, but only 500 different dialogues, each with 3 summaries. We group these rows and score each dialogue once.

*Table 1. The three splits of DialogSum.*

<!-- widths: 7.4 3.2 3.2 3.2 -->
| Statistic (speaker tags not counted as words) | train | validation | test |
|---|---|---|---|
| Dialogues / references per dialogue | 12,460 / 1 | 500 / 1 | 500 / 3 |
| Words per dialogue (mean / median / max) | 121 / 107 / 952 | 120 / 107 / 459 | 125 / 110 / 726 |
| Turns per dialogue (mean) | 9.5 | 9.4 | 9.7 |
| Words per summary (mean) | 20.7 | 18.7 | 17.0 |
| Summaries starting with a speaker tag | 72% | 75% | 71% |
| Summary words / word pairs absent from the dialogue | 32% / 70% | 33% / 72% | 35% / 77% |

What we learned from reading and counting:

- **The summaries follow a style.** They are in the third person and the present tense, one or two sentences long, and most start with a speaker tag ("#Person1# asks...").
- **They are rewritten, not copied.** About one summary word in three does not appear in the dialogue. Even if we always picked the best single turn, by looking at the human summary, we would only reach ROUGE-1/2/L 33.5 / 16.9 / 28.4 on validation.
- **Humans do not agree with each other.** When we score one test summary against the two others, we get 59.6 / 34.1 / 51.8. This is a realistic upper limit for our systems, not 100.
- **Opinions are frequent, and mostly positive.** With the VADER lexicon (a turn counts if its score is at least 0.5 in absolute value), 60% of train dialogues contain only positive turns, 6% only negative ones, 19% both and 15% none. Ignoring "thank you" changes these figures by less than 2 points. A lexicon does not understand irony, so this is only a rough picture.
- **The topic field is not reliable.** The 3 annotators wrote the same topic for only 4% of the test dialogues. We do not use it.
- **A few dialogues are repeated across the splits.** One test dialogue and 33 validation dialogues are also in train, and 6 test dialogues are also in validation. Removing them changes the ROUGE-1 of our two main systems by less than 0.3 points, so we kept the official splits.

**Why the task is difficult.** People say "I" and "you", while a summary says who did what. The important information is often spread over several turns, and sometimes nobody says it directly. This guided our choices: aim for 15 to 25 words, add a rewriting step to the classical system, and ignore very short turns such as "Yes."

## 2. Our systems

### 2.1 Baselines
Four simple methods show what a real system must beat: the first turn (**Lead-1**), the first two turns (**Lead-2**), the **first 23 words** (the average length of a train summary), and one **constant sentence** taken from train and given to every dialogue. The constant sentence never reads the dialogue, so its score shows how many points come from style alone.

### 2.2 System 1: the classical method
This system uses only hand-written rules, word statistics and decision trees. It works in four steps (`rewrite.py` and `classical.py` in `src/dsproj/`). Figure 1 follows one real sentence, from test_275, through them.

![The four steps](figures/pipeline.png)

*Figure 1. The classical system on "Could you hold my umbrella when I get my keys out, please?"*

- **Step 1, split.** Turns are cut into sentences, because one turn can be as long as a whole summary. Greetings, fillers and names used to call someone are removed ("please" disappears here).
- **Step 2, rewrite.** About 25 rules put the sentence in the third person, depending on what the speaker is doing: asking, ordering, suggesting, wishing, giving an opinion or stating a fact. Our sentence is a request, so it becomes "#Person1# asks #Person2# to hold #Person1#'s umbrella when #Person1# gets #Person1#'s keys out." We rewrite before choosing, so the next step judges the text the reader will really see.
- **Step 3, score each sentence.** Boosted decision trees predict the ROUGE score of each sentence from 28 features that we designed: position, speaker, length, type of sentence, numbers, vague pronouns, similarity to the rest of the dialogue (TF-IDF, LexRank), and how often its words are kept in train summaries. The idea of learning what to extract comes from Kupiec et al. (1995). We predict a score, not yes or no, because several sentences can be partly useful.
- **Step 4, choose one or two sentences.** A second model compares the 8 best sentences, alone and in pairs, and keeps the best summary. It decides on length and repetition at the same time. We compared it with MMR (Carbonell & Goldstein, 1998), which needs weights set by hand: our model has a mean ROUGE of 28.3 on validation, against 27.2 for the best of 9 MMR settings. Three small rules help readability: avoid sentences without a verb, slightly lower the score of an unexplained "it" or "that" (by 0.02), and join two sentences that start the same way.

**Training.** We use 35% of train for the word statistics and 65% for the two models. The second model must learn from scores that the first one gives on dialogues it has not seen, otherwise it trusts them too much. So we use 3-fold cross-fitting. Our first version had a single split, and its mean ROUGE moved between 26.8 and 27.9 only because of the random seed. With cross-fitting it stays between 27.9 and 28.3.

### 2.3 System 2: the pretrained transformer
- **Model.** `google/flan-t5-base` (248M parameters, Apache 2.0). It reads a text and writes a new one, which is exactly our task. It can follow an instruction without training, so we can measure what training adds, and it fits on a free Colab GPU.
- **Input.** "Summarize the following dialogue: " and then the dialogue with its speaker tags, cut at 512 tokens. This is enough for 98% of train dialogues.
- **Training.** We fine-tune all the weights on the 12,460 train dialogues: 3 epochs, learning rate 3e-4, batch size 16, 5% warm-up, weight decay 0.01, targets of at most 64 tokens. The model is small enough to train without LoRA. We use fp32 because T5 is unstable in fp16. We keep the epoch with the lowest validation loss (epoch 2).
- **Generation.** Beam search with 4 beams, length penalty 1.0 and at most 80 new tokens, chosen on validation (appendix E). One common setting hurt us: forbidding repeated groups of three tokens. A tag like `#Person1#` is made of several tokens and must be repeated, and with this setting 31% of the summaries had a damaged tag ("#Prerson2#", "#Por2#"). We switched it off.
- **Post-processing.** If the length limit cuts the last sentence, we remove that sentence.

**Models for comparison.** Flan-T5-base without training; Flan-T5-small (77M) trained the same way; Qwen2.5-1.5B-Instruct with 0 and 3 examples in the prompt; and Qwen2.5-0.5B-Instruct with 3. They answer two questions: does size matter, and can a good prompt replace training?

### 2.4 Part B: search and synthesis
> Part B (Tasnime Boujjou), about 1.5 pages: polarity definition, classical and transformer polarity methods, content search, third criterion, synthesis, with the reasons for each choice.

## 3. Experimental setup
- **Rules.** We learn on train, make every choice on validation, and use the test set only at the end, once per system. Nothing was changed after seeing the test results. The random seed is 42.
- **Test data.** All 500 test dialogues with their 3 references, the same for every system.
- **ROUGE.** We report ROUGE-1, ROUGE-2 and ROUGE-L (F1 x 100, with stemming). For each dialogue we keep the reference that matches best. The 95% confidence intervals come from 1,000 bootstrap samples, and two systems are compared on the same dialogues (paired bootstrap).
- **Second evaluation: faithfulness.** ROUGE does not notice invented facts. We therefore measure the share of names and numbers in the summary that really appear in the dialogue.
- **How we choose.** We keep the setting with the best mean ROUGE on validation. If the difference is not significant, we keep the simpler one.
- **Hardware.** A Colab Tesla T4 GPU for the transformers and a CPU for the classical system.

> Part B (Tasnime Boujjou), about 0.5 page: annotation guidelines, sample and seed, the requests, how relevance was judged.

## 4. Results

### 4.1 Main results
*Table 2. All systems and all metrics on the test set (500 dialogues, 3 references). Confidence intervals and direct comparisons are in appendix D.*

<!-- widths: 6.6 2.0 2.0 2.0 2.4 2.0 -->
| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Faithfulness | Avg. words |
|---|---|---|---|---|---|
| Lead-1 | 27.32 | 8.14 | 24.01 | 1.00 | 12.1 |
| Lead-2 | 32.15 | 9.86 | 25.35 | 1.00 | 26.2 |
| First 23 words | 32.99 | 10.40 | 26.32 | 1.00 | 23.0 |
| Constant summary | 29.83 | 4.17 | 22.00 | 1.00 | 21.0 |
| **Classical system** | **40.85** | **17.33** | **33.64** | 1.00 | 23.9 |
| Flan-T5-base, zero-shot | 35.16 | 14.79 | 29.40 | 0.94 | 23.9 |
| Flan-T5-small, fine-tuned | 50.06 | 25.08 | 42.07 | 0.98 | 22.8 |
| **Flan-T5-base, fine-tuned (final system)** | **53.44** | **28.42** | **45.26** | 0.97 | 22.4 |
| Qwen2.5-1.5B-Instruct, zero-shot | 35.36 | 13.40 | 29.08 | 0.90 | 23.4 |
| Qwen2.5-1.5B-Instruct, 3-shot | 40.39 | 16.85 | 34.08 | 0.93 | 17.0 |
| Qwen2.5-0.5B-Instruct, 3-shot | 35.46 | 13.58 | 28.56 | 0.95 | 26.2 |
| Human references | 59.61 | 34.11 | 51.84 | | |

![ROUGE-1 of every system](figures/results.png)

*Figure 2. ROUGE-1 on the test set. Orange: our classical system. Blue: our final transformer.*

- **The fine-tuned transformer is clearly the best.** It is 12.6 points above the classical system (95% CI [11.1, 14.0]) and beats it on 406 of the 500 dialogues.
- **The classical system beats every baseline and equals a much larger model.** It is 7.9 points above the first 23 words ([6.7, 9.0]). Its difference with Qwen2.5-1.5B with 3 examples is not significant (+0.5, between -1.1 and 1.9).
- **Training matters more than size.** Flan-T5-small, once trained, is almost 10 points above Qwen2.5-1.5B with 3 examples, although Qwen is 20 times larger.
- **ROUGE-1 rewards style.** The constant sentence gets 29.8 without reading anything. ROUGE-2 is harder to fool: the same sentence gets only 4.2.
- **Long dialogues are harder.** Between the shortest and the longest third of the test set, ROUGE-1 falls from 57.3 to 50.1 for the transformer and from 42.5 to 39.4 for the classical system.

### 4.2 Faithfulness
Qwen invents the most names and numbers (0.90 without examples, 0.93 with 3). Our final transformer reaches 0.97. The classical system gets 1.00, but this is automatic, because it copies names and numbers from the dialogue.

Neither metric sees **who** does what. In test_273, #Person2# leaves samples with Mr. Grant. Qwen without examples writes the opposite: "Mr. Grant leaves the samples with Person 2". This wrong summary still gets a ROUGE-1 of 71.4, twice the average of that system. This is why we also read the outputs (section 4.5).

### 4.3 What really helps
![What helps](figures/what_helps.png)

*Figure 3. Left: the classical system with and without its two main ideas. Right: the transformer with more and more training data.*

**Classical system.** We removed or added one part at a time and trained again. The full table is in appendix A.

- **Rewriting brings 5.7 points** (95% CI [4.7, 6.7]). It also adds about 4 points to LexRank, a method designed for news, which is already in the third person.
- **Learning what to choose is just as useful:** from 32.7 (LexRank with our rewriting) to 38.6.
- **Word statistics learnt from train summaries** bring 1.3 points. Cutting sentences into smaller pieces did not help, so we left it out.

**Transformer.** How much data is needed? On validation, ROUGE-1 is 31.0 without training, 45.5 with 500 examples, 46.5 with 2,000 and 49.4 with all 12,460. The first 500 examples already bring 79% of the gain, in 5 minutes of training instead of 83. For model size, the small version loses 3.4 points on test but trains almost 4 times faster.

### 4.4 Costs

*Table 3. Hardware, time and size of each system.*

<!-- widths: 4.6 2.4 2.2 3.6 4.2 -->
| System | Hardware | Training | Inference per dialogue (test) | Size |
|---|---|---|---|---|
| Baselines | CPU | none | under 0.01 s | none |
| Classical | CPU | 77 s | 0.05 s | 7.6 MB of decision trees |
| Flan-T5-base, zero-shot | Tesla T4 | none | 0.28 s | 248M parameters |
| Flan-T5-small, fine-tuned | Tesla T4 | 22 min | 0.12 s | 77M, all trained |
| Flan-T5-base, fine-tuned | Tesla T4 | 83 min | 0.35 s | 248M, all trained |
| Qwen2.5-1.5B, 0 / 3 examples | Tesla T4 | none | 0.24 / 0.34 s | 1.54B |
| Qwen2.5-0.5B, 3 examples | Tesla T4 | none | 0.22 s | 0.49B |

### 4.5 Reading the summaries
Our two main systems on test dialogues. Every other system has one success and one failure in appendix F.

*Table 4. What the two main systems write.*

<!-- widths: 2.3 2.0 7.4 5.3 -->
| System | Dialogue | Summary | What we see |
|---|---|---|---|
| Transformer | test_127, success | "Mr. Smith tells #Person1# he went to Yale University and has a B.A. in Economics. He has worked in a bank for the last five years." | Ten turns of interview become two clear sentences |
| Transformer | test_187, failure | "...#Person2# agrees to treat #Person1#." | False: they agree to split the bill |
| Transformer | test_16, failure | "...#Person1# and #Person2# think it's cruel." | Only #Person2# says it is cruel; #Person1# finds it fun |
| Classical | test_319, success | "#Person1# advises #Person2# to pay the excess luggage charge." | One sentence of the dialogue says it all |
| Classical | test_473, failure | "...#Person2# tells #Person1# #Person2# helped break." | The speaker corrects a word ("break... I mean WASH") and the rule keeps the wrong one |
| Classical | test_275, failure | "#Person1# asks #Person2# to hold #Person1#'s umbrella when #Person1# gets #Person1#'s keys out." | A detail; the main fact is the lift home |

**The same dialogue, two systems.** In test_275, Mr. Lee offers Mrs. Word a lift home. The transformer writes "Mr. Lee gives Mrs. Word a lift home and asks her to hold his umbrella." It joins facts from different turns. The classical system must pick existing sentences, and it picked the umbrella.

### 4.6 Part B results
> Part B (Tasnime Boujjou), about 1.5 pages: annotator agreement, accuracy / macro F1 / confusion matrix per polarity method, P@5 and P@10 per search method, check of the syntheses, costs, one success and one failure per method.

## 5. Strengths and weaknesses

*Table 5. Strengths and weaknesses.*

<!-- widths: 3.0 6.0 8.0 -->
| System | Strengths | Weaknesses |
|---|---|---|
| Classical | Trains in 77 seconds without a GPU. We can explain every output by a sentence and a rule. | Cannot say what nobody said (test_275). Breaks on hesitations (test_473). Leaves unclear "it", "that" or "she" in 52 of 500 validation summaries. English only. |
| Fine-tuned Flan-T5-base | Natural sentences. Joins several turns (test_127). Best scores everywhere except faithfulness. | Can give an opinion to the wrong person (test_16) or invent an agreement (test_187). Needs a GPU to train. Hard to explain. |
| Prompted Qwen2.5-1.5B | No training. Three examples add 5 ROUGE-1 points. | Often ignores the format: 205 of 500 summaries have no speaker tag, even with 3 examples. Lowest faithfulness. |

The two main systems fail in different ways. A bad classical summary is usually easy to notice, because it is clumsy or about a detail. A bad transformer summary is well written, so the reader may believe it. For a real user, the second kind of error is more dangerous.

> Part B (Tasnime Boujjou), a few lines: strengths and weaknesses of each Part B method, with examples.

## 6. Conclusion
The fine-tuned transformer writes clearly better summaries than the classical system (ROUGE-1 of 53.4 against 40.9), because it can combine and rephrase what was said, while the classical system can only reuse sentences. But the classical system is not useless: it is 7.9 points above the best baseline and equals a prompted model of 1.5 billion parameters, after 77 seconds of training on a laptop.

We learned three things. Changing the point of view, from "I" to "#Person1#", matters as much as choosing the right sentence. A few hundred examples are enough to get most of the benefit of fine-tuning. And a good ROUGE score does not prove that a summary is true, so some outputs must always be read. We would use the transformer when quality comes first, and the classical system when cost or explanation comes first.

> Part B (Tasnime Boujjou), a few lines: classical against transformer across the two parts.

## 7. Who did what
- **Khadija Benhamida:** Part A, summarization (classical system, transformer system, evaluation).
- **Tasnime Boujjou:** Part B, search and synthesis.

---

## Appendices

### A. Training data, model size and detailed costs
Flan-T5-base on validation, same recipe, 60-token limit (these are the points of Figure 3). The samples of 500 and 2,000 dialogues are drawn separately with seed 42.

<!-- widths: 2.4 3.3 3.2 3.3 1.8 1.4 1.6 -->
| Train dialogues | ROUGE-1 | ROUGE-2 | ROUGE-L | Faith. | Words | Time |
|---|---|---|---|---|---|---|
| 0 (zero-shot) | 31.00 [29.89, 32.14] | 10.86 [9.90, 11.85] | 25.61 [24.57, 26.71] | 0.96 | 24.1 | none |
| 500 | 45.52 [44.45, 46.76] | 20.16 [18.91, 21.42] | 37.47 [36.36, 38.66] | 0.97 | 23.2 | 5.3 min |
| 2,000 | 46.54 [45.33, 47.75] | 21.33 [19.99, 22.59] | 38.27 [37.04, 39.51] | 0.96 | 22.8 | 14.6 min |
| 12,460 (all) | 49.35 [48.05, 50.64] | 24.08 [22.61, 25.47] | 41.50 [40.20, 42.74] | 0.96 | 21.8 | 82.9 min |

**Model size.** With the same recipe and the same 60-token limit, Flan-T5-small reaches 45.6 / 20.4 / 37.2 on validation, against 49.4 / 24.1 / 41.5 for Flan-T5-base. It repeats itself more often (42 summaries with a repeated group of 4 words, against 16). Its best epoch was the last one, so longer training might still help it.

**Detailed costs** for the 500 validation dialogues. Qwen uses greedy decoding and Flan-T5 uses 4 beams, so their times cannot be compared directly.

<!-- widths: 5.4 2.2 2.9 3.6 2.9 -->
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

For the final test, the classical system ran on the CPU of the Colab machine; `costs.csv` says "Tesla T4" because it records the GPU of the machine. Flan-T5-small was trained a second time with the same recipe, because its first checkpoint had not been kept.

**Variants of the classical system** (validation, each one trained again):

<!-- widths: 7.0 2.0 2.0 2.0 4.0 -->
| Variant | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-1 difference |
|---|---|---|---|---|
| Full system | 38.59 | 14.90 | 31.26 | |
| Without rewriting | 32.92 | 10.68 | 26.53 | +5.67 [4.68, 6.69] |
| Without learnt word statistics (salience, language model) | 37.25 | 14.18 | 30.42 | +1.34 [0.54, 2.14] |
| With extra clause candidates (compression) | 38.02 | 14.52 | 30.83 | +0.56 [-0.02, 1.12] |
| LexRank, 2 sentences (best textbook method) | 28.46 | 7.54 | 22.74 | |
| LexRank, 2 sentences + our rewriting | 32.66 | 10.09 | 26.27 | |

### B. Models, datasets and licences
- Dataset: DialogSum, `knkarthick/dialogsum`, CC BY-NC-SA 4.0 (dataset card). Chen, Y., Liu, Y., Chen, L., Zhang, Y. (2021). DialogSum: A Real-Life Scenario Dialogue Summarization Dataset. Findings of ACL.
- `google/flan-t5-base` (Hugging Face Hub), Apache 2.0 (model card, checked 20 Dec 2026). Chung, H. W. et al. (2022). Scaling Instruction-Finetuned Language Models. arXiv:2210.11416.
- `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face Hub), Apache 2.0 (model cards, checked 20 Dec 2026). Qwen Team (2024). Qwen2.5: A Party of Foundation Models; Yang, A. et al. (2024). Qwen2 Technical Report. arXiv:2407.10671.
- Classical system: Porter stemmer (`nltk`), gradient-boosted trees (`scikit-learn`), textbook summarizers for comparison (`sumy`). Kupiec, J., Pedersen, J., Chen, F. (1995). A Trainable Document Summarizer. SIGIR. Erkan, G., Radev, D. (2004). LexRank. JAIR. Carbonell, J., Goldstein, J. (1998). The Use of MMR. SIGIR. No pretrained model.
- Libraries (version tested locally, licence in the package metadata): PyTorch 2.15.0 (BSD and others; Colab uses its own build), transformers 5.27.1, datasets 5.2.0, accelerate 1.16.0, sentencepiece 0.2.3, peft 0.22.0, rouge-score 0.1.2, sumy 0.15.0, nltk 3.10.4 (Apache 2.0); pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1 (BSD); PyYAML 6.0.3, python-docx 1.2.0 (MIT); matplotlib 3.11.2 (PSF licence). Colab may use other versions.
- VADER lexicon: Hutto, C., Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.

### C. Exact settings and how to reproduce
- **Decision trees** (scikit-learn, histogram gradient boosting): 300 trees, learning rate 0.06, at most 31 leaves, at least 60 examples per leaf, L2 = 1.0. The first model learns from 199,993 sentences and the second from 272,702 candidate summaries, in 3 folds. The 3 models of each step are averaged.
- **Qwen prompt** (`prompts/summarize.txt`): "You summarize short dialogues between two people. Write a summary of one to three sentences in the third person, in the style of the examples. Refer to the speakers with their tags exactly as written (#Person1#, #Person2#). Only use facts stated in the dialogue: do not add names, numbers or details that are not there. Output only the summary." The 3 examples are train_9913, train_1763 and train_377.
- **Seed** 42; the test set is all 500 dialogues (`outputs/test_subset_decision.json`).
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
The transformer runs are in the Colab notebooks (`notebooks/`); `T7_final_test.ipynb` reproduces the final test.

### D. Detailed scores
**Test set, with 95% confidence intervals:**

<!-- widths: 4.2 3.3 3.2 3.3 1.5 1.5 -->
| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Faith. | Words |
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

**Direct comparisons between two systems** (ROUGE-1, test set):

<!-- widths: 8.4 3.6 5.0 -->
| Comparison | Difference | 95% CI |
|---|---|---|
| Flan-T5-base final - classical | +12.59 | [11.14, 13.98] |
| Flan-T5-base final - Flan-T5-small | +3.39 | [2.26, 4.48] |
| Flan-T5-base final - Flan-T5-base zero-shot | +18.29 | [16.92, 19.67] |
| Classical - first 23 words | +7.87 | [6.66, 8.97] |
| Classical - Qwen2.5-1.5B, 3-shot | +0.47 | [-1.12, 1.93] |

**Validation set.** We used these numbers to make our choices. They are not test results, and they are lower partly because validation has only 1 reference per dialogue.

<!-- widths: 5.6 3.3 3.2 3.3 1.6 -->
| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Words |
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

Word counts in this table include the speaker tags, unlike the statistics of section 1.

- **Prompting did not replace training.** Qwen2.5-1.5B with 3 examples is the best system without training (34.5), but it stays 15 points below the fine-tuned Flan-T5-base.
- **Examples mostly teach the format.** Without examples, Qwen uses the speaker tags in only 31 of 500 summaries. With 3 examples, 314 summaries use them.
- **The 0.5B model is too small.** It scores 4.5 points below the 1.5B model with the same examples.
- **Test and validation.** Against the first test reference only, the transformer gets 45.9 (validation: 49.5) and the classical system 34.7 (validation: 38.6). Both systems drop, and we do not know why.

### E. Choosing the generation settings
We changed one setting at a time around the default (4 beams, 60 tokens, no repeated group of three tokens), on validation only (`scripts/09_decode_sweep.py`). We did not test combinations.

- **Allowing repetition** gives the largest gain: +4.3 ROUGE-1 (95% CI [3.1, 5.4]). Summaries with a damaged tag fall from 153 to 24 out of 500, and faithfulness rises from 0.85 to 0.96. In exchange, 16 summaries repeat a group of 4 words.
- **Length limit.** With 60 tokens, 90 of 500 summaries reached the limit and 78 stopped in the middle of a sentence. With 80 tokens, only 8 reach it. The gain in mean ROUGE is small but significant: +0.20 (95% CI [+0.01, +0.41]). Limits of 100 and 128 tokens bring nothing more.
- **Fewer beams** barely change ROUGE, but faithfulness falls to 0.62 with 2 beams and 0.39 with 1.

### F. More examples
**Test dialogues, one success and one failure for each other system:**

<!-- widths: 3.2 2.0 6.8 5.0 -->
| System | Dialogue | Summary | What we see |
|---|---|---|---|
| First 23 words | test_333, success | "#Person1#: I'm frustrated. We're supposed to do our assignment on the computer, but I have difficulty getting access to the computers in the" | The problem is said at once, but the text is cut |
| First 23 words | test_402, failure | "#Person1#: Oh, no. Charlie, where is my purse? ... I lost" | Stops before the decision to go back to the hotdog stand |
| Flan-T5-base, no training | test_275, success | "Person1 will give Mrs. Word a lift home." | Correct main fact, but the `#` signs are missing |
| Flan-T5-base, no training | test_154, failure | "#Person1#: Hello? #Person2#: Hello? #Person1#: Hello? ..." | Repeats the dialogue in a loop; the anger is missed |
| Flan-T5-small, trained | test_337, success | "#Person1# helps #Person2# order a glass of lemonade, barbeque wings, and baby-back ribs." | Complete, in the right style |
| Flan-T5-small, trained | test_206, failure | "...#Person1#'s mom promises #Person1# won't make a single noise." | Wrong speaker: the child promises, not the mother |
| Qwen2.5-1.5B, no example | test_170, success | "A tourist asks directions from a local. The local gives her directions to the central department stall and the national bank." | Good content, but no speaker tags |
| Qwen2.5-1.5B, no example | test_273, failure | "Mr. Grant leaves the samples with Person 2 and will contact him next week." | Roles are reversed |
| Qwen2.5-1.5B, 3 examples | test_224, success | "Mr. Simpson accepts #Person1#'s invitation to lunch on Thursday at 12:30." | Short, exact and complete |
| Qwen2.5-1.5B, 3 examples | test_352, failure | "The weather forecast says it will be sunny and mild today, and cloudy and rainy tomorrow." | One detail of a talk about the whole newspaper |
| Qwen2.5-0.5B, 3 examples | test_174, success | "The customer orders a double cheeseburger with fries and a Pepsi." | Correct, but no speaker tags |
| Qwen2.5-0.5B, 3 examples | test_13, failure | "#Person2# has already missed the train..." | False: there is plenty of time, and #Person1# takes the train |

Lead-1 and Lead-2 behave like the first 23 words. The constant sentence is the same for every dialogue, so it has no examples.

**Validation dialogues** read during development:

<!-- widths: 3.2 2.0 6.8 5.0 -->
| System | Dialogue | Summary (shortened) | What we see |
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
