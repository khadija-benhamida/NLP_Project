# Summarizing and Searching Conversations

Khadija Benhamida (Part A), Tasnime Boujjou (Part B)

ESILV, Natural Language Processing mini-project, January 2027

## 1. Data

DialogSum (Chen et al., 2021) contains short everyday conversations between two speakers written `#Person1#` and `#Person2#`. Each one comes with a summary written by a human and a free-text topic. The test file has 1,500 rows, but these are 500 dialogues with three summaries each, so we grouped the rows and we score each dialogue once.

*Table 1. The three splits. Speaker tags are not counted as words.*

<!-- widths: 7.4 3.2 3.2 3.2 -->
| Statistic | train | validation | test |
|---|---|---|---|
| Dialogues / references per dialogue | 12,460 / 1 | 500 / 1 | 500 / 3 |
| Words per dialogue (mean / median / max) | 121 / 107 / 952 | 120 / 107 / 459 | 125 / 110 / 726 |
| Turns per dialogue (mean) | 9.5 | 9.4 | 9.7 |
| Words per summary (mean) | 20.7 | 18.7 | 17.0 |
| Summaries starting with a speaker tag | 72% | 75% | 71% |
| Summary words / word pairs absent from the dialogue | 32% / 70% | 33% / 72% | 35% / 77% |

The reference summaries are short, in the third person and the present tense, and most of them start with a speaker tag. They are really rewritten: about a third of their words do not appear in the dialogue. To see how far copying could go, we picked for each validation dialogue the turn closest to the reference. Even this ideal choice only gets ROUGE-1/2/L of 33.5 / 16.9 / 28.4. Humans do not agree much with each other either. One test reference scored against the two others gets 59.6 / 34.1 / 51.8, which gives an idea of the best score we can hope for.

We used the VADER lexicon to look at opinions, counting a turn when its score is at least 0.5 in absolute value. In train, 60% of the dialogues contain only positive turns, 6% only negative ones, 19% both and 15% none. Removing "thank you" changes this by less than 2 points. VADER does not detect irony, so these are rough figures. We do not use the topic field, because the three annotators gave the same topic for only 4% of the test dialogues.

Some dialogues appear in several splits: one test dialogue and 33 validation dialogues are also in train, and 6 test dialogues are also in validation. Without them, the ROUGE-1 of our two main systems changes by less than 0.3 points.

The main difficulty is the change of point of view. Speakers say "I" and "you", while the summary has to say who did what. The important fact can also be spread over several turns, or never be said directly.

## 2. Systems

### 2.1 Baselines
We use four baselines: the first turn (Lead-1), the first two turns (Lead-2), the first 23 words, which is the average length of a train summary, and a constant summary. The last one is a single train sentence given to every dialogue. It never reads the dialogue, so it shows how many ROUGE points come from the style alone.

### 2.2 Classical system
The system uses hand-written rules, word statistics and decision trees (`src/dsproj/rewrite.py` and `classical.py`). It rewrites the sentences of the dialogue in the third person, then selects one or two of them.

Turns are first cut into sentences, because a single turn can be as long as a whole summary. Greetings, fillers and names used to call someone are removed. About 25 rules then turn each sentence into reported speech, depending on whether it is a question, a request, an order, a suggestion, a wish, an opinion or a statement. For example, "Could you hold my umbrella when I get my keys out, please?" becomes "#Person1# asks #Person2# to hold #Person1#'s umbrella when #Person1# gets #Person1#'s keys out." We rewrite before selecting so that the selection is made on the text the reader will see.

To select, we follow the idea of Kupiec et al. (1995) and learn from examples what is worth extracting. Boosted decision trees predict the ROUGE score of each sentence from 28 features: its position, speaker, length and type, the numbers and vague pronouns it contains, its similarity to the rest of the dialogue (TF-IDF and LexRank), and how often its words are kept in train summaries. We predict a score instead of a yes/no label because several sentences are often partly useful. A second model of the same kind then compares the 8 best sentences, alone and in pairs, and returns the best combination. We also tried MMR (Carbonell and Goldstein, 1998) for this last step, but the best of 9 settings reached a mean ROUGE of 27.2 on validation against 28.3 for our model. Finally, we avoid sentences without a verb, slightly penalize an unexplained "it" or "that", and join two sentences that begin in the same way.

35% of train is used for the word statistics and 65% for the two models. In our first version these two models were trained on one fixed split, and the mean ROUGE moved between 26.8 and 27.9 depending on the random seed. We replaced it with 3-fold cross-fitting, where the second model only sees scores given to dialogues that the first one did not train on. The mean ROUGE is now between 27.9 and 28.3.

### 2.3 Transformer system
We chose `google/flan-t5-base` (248M parameters). It is an encoder-decoder, made to turn one text into another, and it is small enough for a free Colab GPU. It also follows instructions without any training, which lets us measure what fine-tuning adds.

The input is "Summarize the following dialogue: " followed by the dialogue with its tags, cut at 512 tokens, which is enough for 98% of train. We fine-tune all the weights on the 12,460 train dialogues for 3 epochs, with a learning rate of 3e-4, batches of 16, 5% warm-up, a weight decay of 0.01 and targets of at most 64 tokens. LoRA was not needed for a model of this size. We train in fp32 because T5 is unstable in fp16, and we keep the epoch with the lowest validation loss, which was the second.

Summaries are generated with 4 beams, a length penalty of 1.0 and at most 80 new tokens. We first used a common option that forbids repeating three tokens in a row. It damaged the speaker tags in 31% of the summaries (`#Prerson2#`, `#Por2#`), since a tag is made of several tokens and has to be repeated. Removing this option gave 4.3 ROUGE-1 points on validation. If the length limit cuts the last sentence, we delete that sentence.

For comparison we also test Flan-T5-base without training, Flan-T5-small (77M) fine-tuned in the same way, Qwen2.5-1.5B-Instruct with 0 and 3 examples in the prompt, and Qwen2.5-0.5B-Instruct with 3 examples.

### 2.4 Search and synthesis (Part B)
> [Part B, Tasnime Boujjou: polarity definition, classical and transformer polarity methods, content search, third criterion, synthesis, and the reasons for each choice.]

## 3. Experimental setup
We learn on train and make every choice on validation. The test set was used once per system, at the end, and nothing was changed afterwards. All systems are tested on the same 500 dialogues with their 3 references. The seed is 42. The transformers run on a Colab Tesla T4 and the classical system on a CPU.

We report ROUGE-1, ROUGE-2 and ROUGE-L (F1 x 100, with stemming), keeping the best of the three references for each dialogue. Confidence intervals are computed by bootstrap (1,000 samples), and two systems are always compared on the same dialogues. When two settings are not significantly different on validation, we keep the simpler one.

ROUGE does not notice invented facts. As a second evaluation we measure faithfulness, the share of names and numbers of the summary that appear in the dialogue.

> [Part B, Tasnime Boujjou: annotation guidelines, sample and seed, the requests, how relevance was judged.]

## 4. Results

### 4.1 Scores on the test set

*Table 2. Test set, 500 dialogues, 3 references. Confidence intervals are in appendix C.*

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

The fine-tuned Flan-T5-base is clearly the best system. It is 12.6 ROUGE-1 points above the classical one (95% interval 11.1 to 14.0) and wins on 406 of the 500 dialogues. The classical system is 7.9 points above the best baseline (6.7 to 9.0) and at the same level as Qwen2.5-1.5B with 3 examples: the difference is 0.5 points, with an interval from -1.1 to 1.9.

Fine-tuning counts more than size here. Flan-T5-small is 20 times smaller than Qwen2.5-1.5B and still scores almost 10 points higher once it is trained. The constant summary is a useful warning about ROUGE-1: it gets 29.8 without reading anything. Its ROUGE-2 is only 4.2, so ROUGE-2 separates the systems better.

Long dialogues are harder for both systems. From the shortest third of the test set to the longest, ROUGE-1 goes from 57.3 to 50.1 for the transformer and from 42.5 to 39.4 for the classical system.

### 4.2 Faithfulness
Qwen2.5-1.5B invents the most names and numbers (0.90 without examples, 0.93 with 3), while our final transformer is at 0.97. The 1.00 of the classical system means little, because it can only copy names and numbers from the dialogue.

This measure misses one kind of error: it does not check who does what. In test_273, #Person2# leaves samples with Mr. Grant, and Qwen writes "Mr. Grant leaves the samples with Person 2". The roles are reversed, but the summary gets a ROUGE-1 of 71.4, twice the average of this system.

### 4.3 Which parts matter

![Effect of each part](figures/what_helps.png)

*Figure 1. Left: the classical system with and without its two main ideas. Right: the transformer with more training data.*

We removed the parts of the classical system one at a time (Figure 1, left; details in appendix C). Rewriting brings 5.7 points. It also adds about 4 points to LexRank, which was designed for news articles already written in the third person. Learning what to select brings about as much, from 32.7 for LexRank with our rewriting to 38.6. We also tried cutting sentences into shorter clauses. It did not help, so it is not in the final system.

For the transformer, 500 training dialogues are enough for 79% of the total gain, with 5 minutes of training instead of 83 (Figure 1, right). The smaller model loses 3.4 points on the test set (2.3 to 4.5) but trains almost 4 times faster.

### 4.4 Costs

*Table 3. Hardware, time and size.*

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

### 4.5 Examples

*Table 4. Test summaries of the two main systems. The other systems are in appendix D.*

<!-- widths: 2.3 2.0 7.4 5.3 -->
| System | Dialogue | Summary | What we see |
|---|---|---|---|
| Transformer | test_127, success | "Mr. Smith tells #Person1# he went to Yale University and has a B.A. in Economics. He has worked in a bank for the last five years." | Ten turns of interview become two clear sentences |
| Transformer | test_187, failure | "...#Person2# agrees to treat #Person1#." | False: they agree to split the bill |
| Transformer | test_16, failure | "...#Person1# and #Person2# think it's cruel." | Only #Person2# says it is cruel; #Person1# finds it fun |
| Classical | test_319, success | "#Person1# advises #Person2# to pay the excess luggage charge." | One sentence of the dialogue says it all |
| Classical | test_473, failure | "...#Person2# tells #Person1# #Person2# helped break." | The speaker corrects a word ("break... I mean WASH") and the rule keeps the wrong one |
| Classical | test_275, failure | "#Person1# asks #Person2# to hold #Person1#'s umbrella when #Person1# gets #Person1#'s keys out." | A detail; the main fact is the lift home |

test_275 shows the difference between the two approaches. Mr. Lee offers Mrs. Word a lift home, then asks her to hold his umbrella. The transformer writes "Mr. Lee gives Mrs. Word a lift home and asks her to hold his umbrella", which puts together facts from several turns. The classical system has to choose among existing sentences, and it chose the umbrella.

### 4.6 Part B results
> [Part B, Tasnime Boujjou: agreement between annotators, accuracy, macro F1 and confusion matrix of each polarity method, P@5 and P@10 of each search method, check of the syntheses, costs, one success and one failure per method.]

## 5. Strengths and weaknesses
The classical system trains in 77 seconds without a GPU, and each output can be explained by a sentence and a rule. It works well when one sentence carries the main point, as in test_319. It cannot express something nobody said, its rules break on hesitations (test_473), and 52 of 500 validation summaries contain an "it", "that" or "she" that the reader cannot resolve. The rules only work for English.

Flan-T5-base writes natural sentences and combines several turns (test_127). It can also attribute an opinion to the wrong person (test_16) or invent an agreement (test_187). We find these errors more serious than those of the classical system: a bad classical summary is usually clumsy and easy to notice, but a wrong sentence from the transformer reads well and can be believed.

Prompting Qwen needs no training, and 3 examples add 5 points. However, it often ignores the requested format. Even with 3 examples, 205 of 500 summaries contain no speaker tag, and its faithfulness is the lowest.

> [Part B, Tasnime Boujjou: strengths and weaknesses of each method, with examples.]

## 6. Conclusion
On this task the fine-tuned transformer is well ahead of the classical system (ROUGE-1 of 53.4 against 40.9), mainly because it can combine and rephrase what was said. The classical system is still much better than the baselines and matches a prompted model of 1.5 billion parameters, for 77 seconds of training on a laptop. The rewriting rules bring about as much as learning which sentence to choose, and 500 examples are enough for most of what the transformer gains from training. The test_273 example also shows that a high ROUGE score can hide a false summary. We would choose the transformer for quality, and the classical system when there is no GPU or when each output has to be explained.

> [Part B, Tasnime Boujjou: comparison of classical and transformer methods across the two parts.]

## 7. Who did what
Khadija Benhamida did Part A (classical system, transformer system and evaluation). Tasnime Boujjou did Part B (search and synthesis).

## Appendices

### A. Settings and reproduction
Decision trees: histogram gradient boosting from scikit-learn, 300 trees, learning rate 0.06, at most 31 leaves, at least 60 examples per leaf, L2 of 1.0. The 3 models of each step are averaged.

Generation settings were changed one at a time on validation (`scripts/09_decode_sweep.py`). With a limit of 60 tokens, 78 of 500 summaries stopped in the middle of a sentence. With 80 tokens the mean ROUGE gains 0.20 (0.01 to 0.41), and longer limits bring nothing more. Using 1 or 2 beams hardly changes ROUGE, but faithfulness falls to 0.39 and 0.62.

Qwen uses greedy decoding with the prompt in `prompts/summarize.txt`. The 3 examples are train_9913, train_1763 and train_377.

The commands are in `README.md`. `notebooks/T7_final_test.ipynb` reproduces the final test. Flan-T5-small was trained a second time for it, because its first checkpoint had not been kept.

### B. Resources and licences
- Dataset: DialogSum, `knkarthick/dialogsum`, CC BY-NC-SA 4.0 (dataset card). Chen, Y., Liu, Y., Chen, L., Zhang, Y. (2021). DialogSum: A Real-Life Scenario Dialogue Summarization Dataset. Findings of ACL.
- `google/flan-t5-base` (Hugging Face Hub), Apache 2.0 (model card, checked 20 Dec 2026). Chung, H. W. et al. (2022). Scaling Instruction-Finetuned Language Models. arXiv:2210.11416.
- `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face Hub), Apache 2.0 (model cards, checked 20 Dec 2026). Qwen Team (2024). Qwen2.5: A Party of Foundation Models; Yang, A. et al. (2024). Qwen2 Technical Report. arXiv:2407.10671.
- Classical system: Porter stemmer (`nltk`), gradient-boosted trees (`scikit-learn`), textbook summarizers for comparison (`sumy`). Kupiec, J., Pedersen, J., Chen, F. (1995). A Trainable Document Summarizer. SIGIR. Erkan, G., Radev, D. (2004). LexRank. JAIR. Carbonell, J., Goldstein, J. (1998). The Use of MMR. SIGIR. No pretrained model.
- Libraries (version tested locally, licence in the package metadata): PyTorch 2.15.0 (BSD and others; Colab uses its own build), transformers 5.27.1, datasets 5.2.0, accelerate 1.16.0, sentencepiece 0.2.3, peft 0.22.0, rouge-score 0.1.2, sumy 0.15.0, nltk 3.10.4 (Apache 2.0); pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1 (BSD); PyYAML 6.0.3, python-docx 1.2.0 (MIT); matplotlib 3.11.2 (PSF licence). Colab may use other versions.
- VADER lexicon: Hutto, C., Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.

### C. Detailed scores

*Table 5. Test set with 95% confidence intervals.*

<!-- widths: 5.6 3.8 3.8 3.8 -->
| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| Lead-1 | 27.32 [26.04, 28.57] | 8.14 [7.15, 9.07] | 24.01 [22.85, 25.13] |
| Lead-2 | 32.15 [31.18, 33.09] | 9.86 [9.05, 10.74] | 25.35 [24.49, 26.17] |
| First 23 words | 32.99 [32.08, 33.91] | 10.40 [9.60, 11.25] | 26.32 [25.44, 27.10] |
| Constant summary | 29.83 [29.13, 30.55] | 4.17 [3.72, 4.62] | 22.00 [21.43, 22.58] |
| Classical system | 40.85 [39.70, 41.93] | 17.33 [16.26, 18.57] | 33.64 [32.42, 34.81] |
| Flan-T5-base, zero-shot | 35.16 [33.95, 36.37] | 14.79 [13.69, 15.97] | 29.40 [28.20, 30.43] |
| Flan-T5-small, fine-tuned | 50.06 [48.79, 51.34] | 25.08 [23.67, 26.58] | 42.07 [40.66, 43.37] |
| Flan-T5-base, fine-tuned (final system) | 53.44 [52.31, 54.64] | 28.42 [26.99, 29.89] | 45.26 [43.86, 46.63] |
| Qwen2.5-1.5B-Instruct, zero-shot | 35.36 [34.36, 36.42] | 13.40 [12.44, 14.41] | 29.08 [28.11, 29.97] |
| Qwen2.5-1.5B-Instruct, 3-shot | 40.39 [39.15, 41.62] | 16.85 [15.70, 18.03] | 34.08 [32.88, 35.19] |
| Qwen2.5-0.5B-Instruct, 3-shot | 35.46 [34.41, 36.52] | 13.58 [12.58, 14.56] | 28.56 [27.49, 29.59] |
| Human references | 59.61 | 34.11 | 51.84 |

*Table 6. Variants of the classical system on validation, each one trained again.*

<!-- widths: 7.0 2.0 2.0 2.0 4.0 -->
| Variant | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-1 difference |
|---|---|---|---|---|
| Full system | 38.59 | 14.90 | 31.26 | |
| Without rewriting | 32.92 | 10.68 | 26.53 | +5.67 [4.68, 6.69] |
| Without learnt word statistics (salience, language model) | 37.25 | 14.18 | 30.42 | +1.34 [0.54, 2.14] |
| With extra clause candidates (compression) | 38.02 | 14.52 | 30.83 | +0.56 [-0.02, 1.12] |
| LexRank, 2 sentences (best textbook method) | 28.46 | 7.54 | 22.74 | |
| LexRank, 2 sentences + our rewriting | 32.66 | 10.09 | 26.27 | |

*Table 7. Validation scores used for our choices (500 dialogues, 1 reference).*

<!-- widths: 9.5 2.5 2.5 2.5 -->
| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| Lead-1 | 22.39 | 6.06 | 19.72 |
| Lead-2 | 28.15 | 7.52 | 21.88 |
| First 23 words | 28.46 | 7.66 | 22.56 |
| Constant summary | 26.22 | 2.20 | 18.64 |
| Flan-T5-base, zero-shot | 30.06 | 11.27 | 25.66 |
| Flan-T5-base, fine-tuned (default decoding) | 45.06 | 21.54 | 37.89 |
| Flan-T5-base, fine-tuned (tuned decoding, no n-gram blocking, 60 tokens) | 49.35 | 24.08 | 41.50 |
| Flan-T5-base, fine-tuned (same, 80 tokens) | 49.63 | 24.27 | 41.63 |
| Flan-T5-base, final system (same, cut endings removed) | 49.49 | 24.23 | 41.56 |
| Flan-T5-small, fine-tuned (same recipe, 60 tokens) | 45.63 | 20.37 | 37.20 |
| Flan-T5-base, zero-shot, tuned decoding | 31.00 | 10.86 | 25.61 |
| Qwen2.5-1.5B-Instruct, zero-shot | 28.77 | 8.98 | 22.86 |
| Qwen2.5-1.5B-Instruct, 3-shot | 34.45 | 11.94 | 28.61 |
| Qwen2.5-0.5B-Instruct, 3-shot | 29.93 | 9.20 | 23.67 |
| Classical system (rewrite, rank, combine) | 38.59 | 14.90 | 31.26 |

Validation has one reference per dialogue, so these scores are lower than on test. With the first test reference only, the transformer gets 45.9 (49.5 on validation) and the classical system 34.7 (38.6). We could not explain this drop.

### D. Examples for the other systems
Lead-1 and Lead-2 behave like the first 23 words, and the constant summary is the same for every dialogue, so they are not in the table.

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
