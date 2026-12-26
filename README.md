# Smart Text Classifier

Predicts the topic of a short message: Safety, Learning, IT Support or General.
It uses TF-IDF + Logistic Regression (classical machine learning, not an LLM), and compares it with Multinomial Naive Bayes.
The dataset is synthetic text only.

## Setup
```bash
python -m venv .venv
source .venv/Scripts/activate    # Git Bash on Windows
pip install -r requirements.txt
```

## Run
Run these after setup, in the project folder. Run `train.py` first, because it saves the model the others use.

```bash
python train.py       # train and print results
python predict.py     # type a message, q to quit
python app.py         # web page at http://127.0.0.1:5000
```

In PowerShell, activate with `.venv\Scripts\activate`.

## Test results
- Training accuracy: 1.00 (80 messages)
- Test accuracy: 0.75 (20 messages, 5 per class)
- The model mostly confuses General and Safety messages.

| Class | Precision | Recall |
|---|---|---|
| General | 0.60 | 0.60 |
| IT Support | 1.00 | 0.80 |
| Learning | 1.00 | 0.80 |
| Safety | 0.57 | 0.80 |

Confusion matrix (rows = true, columns = predicted: General, IT Support, Learning, Safety):

```
[[3 0 0 2]
 [0 4 0 1]
 [1 0 4 0]
 [1 0 0 4]]
```

## Error analysis

| Message | True | Predicted | Why it failed |
|---|---|---|---|
| I want to learn Python from the beginning | Learning | General | The words "learn" and "python" appear in only this one message in the whole dataset, so the model never saw them in training. Learning messages in the data are mostly questions ("How...", "What...", "Explain..."), and this is a statement made of common words, so it fell to General. |
| I got an electric shock from the switchboard | Safety | General | "switchboard" never appears in training. "electric" and "shock" appear in the data only in Learning questions ("Why do electric wires spark?", "How is an electric shock different from a short circuit?"), and other Safety messages use "electrical", which TF-IDF treats as a different word. So there was no Safety evidence to match. |
| The scanner in the admin office is not responding | IT Support | Safety | The words "scanner" and "admin" never appear elsewhere in the dataset, so the model ignored them. What it could use was the sentence shape. Many Safety messages report faulty equipment in a place ("The emergency lights are not working on our floor", "The fire exit on the second floor is blocked"), and this message has the same pattern. The topic is IT, but the wording matches Safety. |
| There is a blood donation drive in the main hall on Wednesday | General | Safety | The words "blood", "donation", "main", "hall" and "Wednesday" were never seen in training, so the model ignored them. Common words like "is" and "there" pushed it to Safety, probably because many Safety messages use "There is". |
| Tomorrow is a dress casual day for everyone | General | Safety | Important words like "casual" and "everyone" were never seen in training. With very few useful clues, the model relied on common words and picked Safety instead of General. |

### Limitation
"There is a blood donation drive in the main hall on Wednesday" is labelled General, but the model predicted Safety. A person could label it either way, so a message like this will always be unreliable.

## Unseen tests

I wrote 6 new messages that are not in the dataset, with the label I expected for each one. The model got 6 of 6 correct, including a similar-word pair about "password": "Please reset my account password" was predicted as IT Support, and "Remember to lock the cupboard with your password sheet" was predicted as General.

This is a small, easy sample made of words the model has seen, so it does not replace the test-set score of 0.75.

## Naive Bayes comparison

Both models use the same TF-IDF features and the same 80/20 split (random_state=42).

| Model | Test accuracy |
|---|---|
| Logistic Regression | 0.75 (15/20) |
| Multinomial Naive Bayes | 0.75 (15/20) |

The two models disagreed on 3 of the 20 test messages:

| Message | True | LR | NB | Why they differ |
|---|---|---|---|---|
| I got an electric shock from the switchboard | Safety | General | IT Support | Both are wrong. "switchboard" never appears in training and "electric" and "shock" appear only in Learning messages, so both models fall back on common words and land on different wrong classes. |
| Tomorrow is a dress casual day for everyone | General | Safety | General | The only word the models saw in training is "tomorrow", in one General message; "casual" and "everyone" never appear in training. With so little evidence, the result depends on how each model treats common words. Naive Bayes stayed with General. Logistic Regression went to Safety, and the cause is not clear from the data. |
| Which online course teaches web development well? | Learning | Learning | General | "online", "course", "teaches" and "web" never appear in the training messages ("websites" is a different word). The models had almost no matching words, and Logistic Regression got it right while Naive Bayes defaulted to General. The cause is not clear from the data. |

Naive Bayes multiplies one probability per word for each class and treats the words as independent. Logistic Regression learns weights across all the words together, so it can rely more on a few strong words. When a message has few words the model knows, the two can choose differently.

Both models scored the same, and each was right on one of the messages they disagreed about. With only 20 test messages, this is too small a difference to say that either model is better.

## Three lessons learned
1. Training accuracy of 1.00 only shows that the model memorised the 80 training messages. The test score of 0.75 is the honest result.
2. With only 20 test messages, one mistake changes a class score a lot, so the numbers are rough.
3. The model learns word patterns, not meaning. Messages about faulty equipment appear in both Safety and IT Support, so a sentence like "The scanner ... is not responding" looks like Safety unless the dataset has enough IT-specific words. Adding more varied IT Support messages would help.