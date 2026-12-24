# Smart Text Classifier

Predicts the topic of a short message: Safety, Learning, IT Support or General.
It uses TF-IDF + Logistic Regression (classical machine learning, not an LLM).
The dataset is synthetic text only.

## Setup
```bash
python -m venv .venv
source .venv/Scripts/activate    # Git Bash on Windows
pip install -r requirements.txt
```

## Run
(Ayushi: add the exact commands for train.py, predict.py and app.py)

## Test results
- Training accuracy: 1.00 (80 messages)
- Test accuracy: 0.75 (20 messages, 5 per class)
- The model mostly confuses General and Safety messages.

(Ayushi: add the confusion matrix and per-class precision and recall from metrics.py)

## Error analysis

| Message | True | Predicted | Why it failed |
|---|---|---|---|
| I want to learn Python from the beginning | Learning | General | The words "learn" and "python" appear in only this one message in the whole dataset, so the model never saw them in training. Learning messages in the data are mostly questions ("How...", "What...", "Explain..."), and this is a statement made of common words, so it fell to General. |
| I got an electric shock from the switchboard | Safety | General | "switchboard" never appears in training. "electric" and "shock" appear in the data only in Learning questions ("Why do electric wires spark?", "How is an electric shock different from a short circuit?"), and other Safety messages use "electrical", which TF-IDF treats as a different word. So there was no Safety evidence to match. |
| The scanner in the admin office is not responding | IT Support | Safety | The words "scanner" and "admin" never appear elsewhere in the dataset, so the model ignored them. What it could use was the sentence shape. Many Safety messages report faulty equipment in a place ("The emergency lights are not working on our floor", "The fire exit on the second floor is blocked"), and this message has the same pattern. The topic is IT, but the wording matches Safety. |
| (Ayushi's case 1) | | | |
| (Ayushi's case 2) | | | |
| (Ayushi's case 3) | | | |

### Limitation
"There is a blood donation drive in the main hall on Wednesday" is labelled General, but the model predicted Safety. A person could label it either way, so a message like this will always be unreliable.

## Three lessons learned
1. Training accuracy of 1.00 only shows that the model memorised the 80 training messages. The test score of 0.75 is the honest result.
2. With only 20 test messages, one mistake changes a class score a lot, so the numbers are rough.
3. The model learns word patterns, not meaning. Messages about faulty equipment appear in both Safety and IT Support, so a sentence like "The scanner ... is not responding" looks like Safety unless the dataset has enough IT-specific words. Adding more varied IT Support messages would help.