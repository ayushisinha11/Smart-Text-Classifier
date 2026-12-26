# Naive Bayes vs Logistic Regression

We tested both models on the same 20 messages. Both got 15 right (75%).

## Where they gave different answers
| Message | Correct label | Logistic Regression | Naive Bayes |

| I got an electric shock from the switchboard | Safety | General | IT Support |
| Tomorrow is a dress casual day for everyone | General | Safety | General |
| Which online course teaches web development well? | Learning | Learning | General |

## Why the answers can be different
Both models get the same word numbers from TF-IDF, but they use them in different ways. Naive Bayes checks how often each word goes with each class and treats every word separately. Logistic Regression adjusts the importance of words so that it makes fewer mistakes while training. When a message has few known words, the two can choose different labels.

## What I found
I can't say one model is better, because both got the same score. Each one got one message right that the other got wrong, and both got the electric shock message wrong. Also, 20 test messages are too few to decide.