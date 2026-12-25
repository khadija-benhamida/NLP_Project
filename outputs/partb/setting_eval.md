# Setting classifier (TF-IDF + logistic regression, trained on train weak labels)

Training: 12460 train dialogues, 293 s on CPU; C=4.0 chosen by 3-fold CV (macro-F1 0.6089).
Check on validation weak labels (500 dialogues; labels from the topic field by the same rules, so noisy): accuracy 0.626, macro-F1 0.649.

Weak-label distribution in train: other 6950, social_leisure 1313, shopping 746, travel_transport 722, workplace 704, education 431, job_interview 396, housing 279, bank_finance 275, restaurant 241, hotel 207, medical 196

Predicted settings in the collection: other 393, social_leisure 127, travel_transport 97, shopping 85, workplace 84, education 46, restaurant 41, job_interview 38, medical 25, hotel 24, housing 22, bank_finance 18

```
                  precision    recall  f1-score   support

   job_interview       0.59      0.77      0.67        13
      restaurant       0.44      0.67      0.53        12
           hotel       0.69      0.85      0.76        13
         medical       0.55      0.79      0.65        14
        shopping       0.51      0.77      0.62        31
    bank_finance       1.00      0.70      0.82        10
travel_transport       0.55      0.71      0.62        38
         housing       0.73      0.89      0.80         9
       education       0.54      0.93      0.68        15
       workplace       0.33      0.58      0.42        24
  social_leisure       0.46      0.73      0.57        44
           other       0.83      0.53      0.65       277

        accuracy                           0.63       500
       macro avg       0.60      0.74      0.65       500
    weighted avg       0.70      0.63      0.63       500

```

Confusion matrix (rows = weak label, columns = predicted; order job_interview, restaurant, hotel, medical, shopping, bank_finance, travel_transport, housing, education, workplace, social_leisure, other):

```
   job_interview  10   0   0   0   0   0   0   0   1   1   0   1
      restaurant   0   8   0   0   0   0   0   0   1   0   1   2
           hotel   0   0  11   0   0   0   1   0   0   0   1   0
         medical   0   0   0  11   0   0   0   0   0   0   0   3
        shopping   0   0   0   0  24   0   0   0   0   1   1   5
    bank_finance   0   0   0   0   0   7   0   0   0   0   0   3
travel_transport   0   0   0   0   1   0  27   0   0   1   4   5
         housing   0   0   1   0   0   0   0   8   0   0   0   0
       education   0   0   0   0   0   0   0   0  14   1   0   0
       workplace   2   0   0   0   0   0   1   0   1  14   2   4
  social_leisure   0   0   0   0   1   0   0   0   3   0  32   8
           other   5  10   4   9  21   0  20   3   6  24  28 147
```
