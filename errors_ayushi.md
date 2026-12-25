# Error analysis (Ayushi)

## 1. "I want to learn Python from the beginning"
True: Learning, Predicted: General

Why: The words "want", "learn", "python" and "beginning" were never in the training data, so the model ignored them. Common words like "the", "from" and "to" pushed it towards General.

## 2. "I got an electric shock from the switchboard"
True: Safety, Predicted: General

Why: "shock" and "switchboard" were never in the training data. The remaining words gave only very weak clues, so the model missed that this was a safety problem.

## 3. "There is a blood donation drive in the main hall on Wednesday"
True: General, Predicted: Safety

Why: "blood", "donation", "main", "hall" and "Wednesday" were never in the training data. Common words like "is" and "there" pushed it towards Safety, probably because many Safety messages use "There is".

## Possible improvement
Add more varied training messages and try ignoring common words. The model only knows words it saw in training.

## Ambiguous example (limitation)
"How do I report a fire?" was predicted as Learning. It can be read as a question to learn from or as a safety request, but the model gives only one label.

## Unseen messages tried with predict.py
| Message | Predicted |
|---|---|
| There is smoke in the corridor | Safety |
| Can you explain how a queue works? | Learning |
| My laptop is not connecting to the wifi | IT Support |
| The office will be closed on Friday | General |
| How do I report a fire? | Learning |