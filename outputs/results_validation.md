Split: validation (500 dialogues, [1] reference(s) each; F1 x 100)

| system | rouge1 | rouge2 | rougeL | faithfulness | avg_words | n |
|---|---|---|---|---|---|---|
| baseline_constant | 26.22 [25.49, 26.95] | 2.2 [1.82, 2.57] | 18.64 [18.06, 19.22] | 1.0 | 21.0 | 500 |
| baseline_first23words | 28.46 [27.59, 29.49] | 7.66 [6.93, 8.41] | 22.56 [21.8, 23.4] | 1.0 | 23.0 | 500 |
| baseline_lead1 | 22.39 [21.25, 23.54] | 6.06 [5.26, 6.91] | 19.72 [18.72, 20.79] | 1.0 | 11.8 | 500 |
| baseline_lead2 | 28.15 [27.24, 29.17] | 7.52 [6.77, 8.29] | 21.88 [21.06, 22.78] | 1.0 | 25.9 | 500 |
| (reference 1, avg length) |  |  |  |  | 20.9 | 500 |