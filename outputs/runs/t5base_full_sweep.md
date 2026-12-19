Decoding sweep on validation (500 dialogues, oat) for `/content/drive/MyDrive/nlp_project/checkpoints/t5base_full`

| setting | ROUGE-1 | ROUGE-2 | ROUGE-L | mean | words | faithfulness | s/dialogue |
|---|---|---|---|---|---|---|---|
| beams=4 lp=1.0 max=60 nr=0 **best** | 49.35 | 24.08 | 41.5 | 38.31 | 21.8 | 0.9594 | 0.288 |
| beams=4 lp=0.8 max=60 nr=3 | 45.26 | 21.55 | 38.11 | 34.97 | 22.2 | 0.849 | 0.282 |
| beams=4 lp=1.0 max=60 nr=3 (default) | 45.06 | 21.54 | 37.89 | 34.83 | 22.9 | 0.8506 | 0.29 |
| beams=2 lp=1.0 max=60 nr=3 | 45.13 | 21.29 | 38.03 | 34.82 | 22.2 | 0.6163 | 0.175 |
| beams=4 lp=1.0 max=40 nr=3 | 44.7 | 21.12 | 37.64 | 34.49 | 20.4 | 0.8445 | 0.206 |
| beams=6 lp=1.0 max=60 nr=3 | 44.49 | 21.54 | 37.4 | 34.48 | 22.9 | 0.9087 | 0.401 |
| beams=4 lp=1.2 max=60 nr=3 | 44.65 | 21.2 | 37.44 | 34.43 | 23.7 | 0.8518 | 0.283 |
| beams=1 lp=1.0 max=60 nr=3 | 42.53 | 19.91 | 36.78 | 33.07 | 19.7 | 0.3893 | 0.121 |

Best vs default (paired bootstrap, difference x100, 95% CI): rouge1 +4.30 [3.13, 5.40]; rouge2 +2.55 [1.29, 3.73]; rougeL +3.61 [2.45, 4.71]
Rule: if the CI contains 0, the difference is noise: keep the simpler/faster setting.