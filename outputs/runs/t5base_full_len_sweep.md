Decoding sweep on validation (500 dialogues, grid) for `/content/drive/MyDrive/nlp_project/checkpoints/t5base_full`

| setting | ROUGE-1 | ROUGE-2 | ROUGE-L | mean | words | faithfulness | s/dialogue |
|---|---|---|---|---|---|---|---|
| beams=4 lp=1.0 max=80 nr=0 **best** | 49.63 | 24.27 | 41.63 | 38.51 | 22.6 | 0.9579 | 0.344 |
| beams=4 lp=1.0 max=100 nr=0 | 49.64 | 24.27 | 41.63 | 38.51 | 22.6 | 0.958 | 0.352 |
| beams=4 lp=1.0 max=128 nr=0 | 49.64 | 24.27 | 41.63 | 38.51 | 22.6 | 0.958 | 0.351 |
| beams=4 lp=1.0 max=60 nr=0 (reference) | 49.35 | 24.08 | 41.5 | 38.31 | 21.8 | 0.9594 | 0.276 |

Best vs beams=4 lp=1.0 max=60 nr=0 (paired bootstrap, difference x100, 95% CI): rouge1 +0.28 [0.06, 0.51]; rouge2 +0.19 [-0.01, 0.41]; rougeL +0.13 [-0.08, 0.35]
Rule: if the CI contains 0, the difference is noise: keep the simpler/faster setting.