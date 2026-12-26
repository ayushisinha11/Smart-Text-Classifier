# Learning Journal: Akanksha

## 21 Dec
- Cloned the shared repo and learned the basic git flow: branch, add, commit, push.
- Set up a Python virtual environment and installed scikit-learn, pandas and jupyter.
- Learned that a dataset is a table of messages (text) with the correct topic (label) next to each one.

## 22 Dec
- Wrote dataset part 2: 25 IT Support and 25 General messages, all synthetic.
- Added similar-word pairs with different intent, such as password messages that are IT Support in one case and General in another.
- Pushed `data/part2.csv` on my own branch and learned that `U` in VS Code means an untracked file.

## 23 Dec
- Merged my dataset with Ayushi's part into `data/data.csv`, and checked the class counts and duplicates.
- Learned what a stratified split is: the train and test sets keep the same class proportions. I used `test_size=0.2` and `random_state=42`.

## 24 Dec
- Built the pipeline: TF-IDF turns text into numbers, then Logistic Regression predicts the label. A pipeline runs both steps with one call.
- Training accuracy was 1.00 and test accuracy was 0.75. The training score only shows memorising, so the test score is the real result.
- Wrote `find_errors.py` and found 5 wrong predictions out of 20. For three of them I searched `data.csv` to find why:
  - "learn" and "python" appear only once in the whole dataset.
  - "switchboard" was never seen, and "electric shock" appears only in Learning questions.
  - The scanner message has the same shape as Safety messages about faulty equipment.
- Learned that the model matches word patterns, not meaning.
- Opened my first pull request and started `test_unseen.py`.

## Questions I still have
- How could I add more IT Support vocabulary without just copying messages?
- When do the Naive Bayes predictions differ from Logistic Regression?

## 26 Dec
- Wrote `test_unseen.py`, which loads `model.joblib` and runs new messages through it with the expected label next to each one.
- Result: 6 of 6 unseen messages were correct, including the password pair. "Please reset my account password" was IT Support and "Remember to lock the cupboard with your password sheet" was General.
- Lesson: this sample is small and easy, because the messages use words the model has seen. It doesn't prove the model is better than the 0.75 score on the 20-message test set, so I shouldn't claim that.
- Plan: add harder messages (words not in the data, a typo, an ambiguous message) and record which ones fail as limitations.
- Learned that a terminal can add stray characters when pasting a command, so it's safer to type commands by hand.
- Ran Naive Bayes: both models scored 0.75 but disagreed on 3 of 20 messages
## Questions I still have
- Why will Naive Bayes predict differently from Logistic Regression on some messages?