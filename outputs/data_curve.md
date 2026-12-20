Data-efficiency curve, Flan-T5-base, validation (500 dialogues, 1 reference)

| train examples | system | ROUGE-1 | ROUGE-2 | ROUGE-L | faithfulness | words | training (min, T4) |
|---|---|---|---|---|---|---|---|
| 0 | flan_t5_base_zeroshot_nr0 | 31.0 | 10.86 | 25.61 | 0.9634 | 24.1 | 0.0 |
| 500 | t5base_500 | 45.52 | 20.16 | 37.47 | 0.9695 | 23.2 | 5.3 |
| 2,000 | t5base_2000 | 46.54 | 21.33 | 38.27 | 0.9613 | 22.8 | 14.6 |
| 12,460 | t5base_full_best | 49.35 | 24.08 | 41.5 | 0.9594 | 21.8 | 82.9 |
