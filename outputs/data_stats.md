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

Top word after the leading tag (train): tells (1506), and (1155), wants (725), asks (674), is (563), helps (347), thinks (284), invites (219), has (179), suggests (130), will (109), calls (102)

Top topics (train): shopping (174), job interview (161), daily casual talk (125), phone call (89), order food (79), interview (77), social meeting (56), business talk (48), see a doctor (46), weather (42)

Test extra: {"human_ceiling_each_ref_vs_other_two": {"rouge1": 59.61, "rouge2": 34.11, "rougeL": 51.84}, "topic_agreement_between_the_3_annotators": {"all_3_topics_identical": 0.04, "2_distinct_topics": 0.26, "3_distinct_topics": 0.7}, "std_of_reference_length_within_a_dialogue": 2.72}

Validation extractive oracle: {"extractive_oracle": {"best_single_turn": {"rouge1": 33.47, "rouge2": 16.85, "rougeL": 28.35}, "best_two_turns": {"rouge1": 38.43, "rouge2": 18.21, "rougeL": 31.11}}}