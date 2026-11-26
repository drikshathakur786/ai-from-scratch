
"""
Step 2: Machine Learning Fundamentals
Experiment: Understanding Underfitting and Overfitting

We train decision tree models with different maximum depths
and compare their training and testing accuracy.
"""

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# 1. Generate a sample classification dataset
X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=5,
    n_redundant=5,
    n_classes=2,
    flip_y=0.15,
    class_sep=0.8,
    random_state=42
)

# X contains the input features.
# y contains the correct class labels.


# 2. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# The model learns from training data.
# Test data is kept separate to evaluate performance
# on examples the model did not train on.


# 3. Try decision trees with different levels of complexity
depths = [2, 5, None]

print("Comparing Decision Tree Models")
print("-" * 55)

for depth in depths:

    # Create a decision tree
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    # Calculate accuracy
    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    test_accuracy = accuracy_score(
        y_test, test_predictions
    )

    # Display results
    print(f"\nMaximum depth: {depth}")
    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Testing accuracy:  {test_accuracy:.2%}")

print("\nExperiment completed.")
