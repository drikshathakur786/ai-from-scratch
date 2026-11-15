"""
AI Foundations: Rule-based spam detection vs. machine learning.

This is a deliberately tiny teaching example. It demonstrates the
difference between hand-written rules and a model trained from labelled
examples. It is not a production spam filter.
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


# Approach 1: a person writes the rules manually.
def rule_based_is_spam(message: str) -> bool:
    message = message.lower()
    return "lottery" in message or "free money" in message


# A tiny training dataset.
# Each message has a label: 1 = spam, 0 = not spam.
messages = [
    "win a free prize now",
    "claim your free money today",
    "you won the lottery click here",
    "urgent offer limited time click now",
    "free gift card claim now",
    "are we meeting for lunch tomorrow",
    "please review the report before the meeting",
    "can you send me the notes from class",
    "happy birthday hope you have a great day",
    "the project deadline is moved to friday",
]

labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]


# Convert text into numerical word-count features.
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(messages)

# Train a simple Naive Bayes text classifier.
model = MultinomialNB()
model.fit(X_train, labels)


# New messages that were not included in the training examples.
test_messages = [
    "claim your free prize today",
    "can you review the notes before lunch",
    "you won the lottery",
    "limited time free gift click now",
]

print("Rule-based approach vs. machine-learning approach")
print("-" * 62)

for message in test_messages:
    rule_prediction = rule_based_is_spam(message)

    # Use transform(), not fit_transform(), for new messages.
    X_new = vectorizer.transform([message])
    ml_prediction = model.predict(X_new)[0] == 1

    print(f"\nMessage: {message!r}")
    print(f"  Rule-based prediction:       {'SPAM' if rule_prediction else 'NOT SPAM'}")
    print(f"  Machine-learning prediction: {'SPAM' if ml_prediction else 'NOT SPAM'}")

print("\nNote: This tiny dataset is for learning only.")
print("A real spam filter needs much more representative data and evaluation.")
