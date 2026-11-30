# Step 2: Machine Learning Fundamentals

Machine Learning (ML) is a branch of Artificial Intelligence in which computers learn patterns from data and use those patterns to make predictions or decisions.

In this chapter, we will understand how machine learning models learn, how their performance is evaluated, and how they perform on new, unseen data.

The goal is to understand the concepts rather than just memorise definitions.

---

## 1. What Is a Machine Learning Model?

⭐ **Important interview topic**

A machine learning model is a mathematical function that learns patterns from data and uses those patterns to produce predictions.

For example, a house-price prediction model can use:
- Size of the house
- Number of bedrooms
- Location
- Age of the property

It uses these inputs to estimate the house price.

A simple mathematical representation is:

`price = w × size + b`

Where:

- `size` is the input.
- `w` is the weight, which determines how strongly size affects the prediction.
- `b` is the bias, which shifts the prediction.
- `price` is the predicted output.

The values of `w` and `b` are called **parameters**. A model learns these values during training.

Real-world models can contain millions or even billions of parameters.

---

## 2. How Does a Machine Learning Model Learn?

⭐ **Very important interview topic**

A model learns by making predictions, measuring its mistakes and adjusting its parameters to improve future predictions.

This process is called **training**.

### The training process

**Step 1: Training data**

The model receives examples containing inputs and their correct outputs.

| House size | Actual price |
|---|---:|
| 1,000 sq. ft. | ₹40 lakh |
| 1,500 sq. ft. | ₹60 lakh |
| 2,000 sq. ft. | ₹80 lakh |

**Step 2: Prediction**

The model uses its current parameters to predict an output.

For example, it predicts ₹50 lakh for a house whose actual price is ₹60 lakh.

**Step 3: Calculate loss**

The difference between the predicted and actual values represents prediction error.

A **loss function** measures how wrong the model's predictions are. A lower loss generally means better predictions.

**Step 4: Update parameters**

The model adjusts its parameters to reduce the loss.

One commonly used optimisation algorithm is **Gradient Descent**.

Gradient descent calculates how changing parameters affects the loss and updates them in a direction that reduces it.

Think of standing on a hill and taking steps downhill to reach the lowest point.

**Step 5: Repeat**

The model repeats prediction, loss calculation and parameter updates until it learns useful patterns.

### Important terminology

- **Training:** Process of teaching a model using data.
- **Loss function:** Measures how wrong the predictions are.
- **Optimisation:** Adjusting parameters to reduce loss.
- **Gradient Descent:** An optimisation algorithm used to reduce loss.
- **Parameters:** Values learned by a model during training.

---

## 3. Features and Labels

⭐ **Important interview topic**

In supervised machine learning, data generally contains two important components:

**Features:** Input variables used by the model to make predictions.

**Labels:** Correct outputs the model is expected to predict.

Example: Email spam detection

- Features: Words in the email, sender information and other email characteristics.
- Label: Spam or Not Spam.

The model learns relationships between features and their corresponding labels.

Machine learning algorithms generally work with numerical data, so text and categories often need to be converted into numerical representations.

---

## 4. Training, Validation and Test Data

⭐ **Very important interview topic**

A dataset is commonly divided into three parts to understand how well a model learns and whether it can perform on unseen data.

### 1. Training set

Used to teach the model. The model learns patterns and updates its parameters using this data.

### 2. Validation set

Used during model development to:
- Compare different models.
- Tune hyperparameters.
- Detect overfitting.
- Select the best model settings.

### 3. Test set

Used for the final evaluation of the selected model.

It contains data that was not used for training or model selection and helps estimate performance on unseen examples.

### Example data split

A common split is:

- 70% Training
- 15% Validation
- 15% Testing

These percentages are not fixed rules. The split depends on the dataset and problem.

### Data Leakage

⭐ **Important interview topic**

Data leakage happens when information that should not be available during training is accidentally used by the model.

It can make a model appear more accurate than it actually is.

Example: Using test-set information while selecting model settings. This makes the final test result unreliable.

**Remember:** The test set should be kept separate until final evaluation.

### Cross-Validation

⭐ **Important interview topic**

Cross-validation is a technique used to evaluate a model more reliably by splitting the training data into multiple parts.

In **K-Fold Cross-Validation**:

1. Data is divided into K equal-sized folds.
2. The model trains on K-1 folds.
3. The remaining fold is used for validation.
4. This process repeats until every fold has been used for validation.
5. The results are averaged.

For example, in 5-fold cross-validation, the model is trained and validated five times using different data splits.

It helps us understand whether model performance is consistent across different subsets of data.

---

## 5. Classification vs Regression

⭐ **Very important interview topic**

These are two common types of supervised machine learning problems.

### Classification

Classification predicts a category or class.

Examples:
- Email: Spam or Not Spam.
- Transaction: Fraudulent or Genuine.
- Image: Cat, Dog or Bird.

Types:
- **Binary classification:** Two possible classes.
- **Multiclass classification:** More than two possible classes.

### Regression

Regression predicts a numerical value.

Examples:
- House prices.
- Temperature.
- Monthly sales.
- Delivery time.

### Comparison

| Classification | Regression |
|---|---|
| Predicts categories | Predicts numerical values |
| Output is a class or label | Output is a numerical quantity |
| Example: Spam or Not Spam | Example: House price |
| Metrics: Accuracy, Precision, Recall, F1 | Metrics: MAE, RMSE |

### Connection with LLMs

An LLM predicts the next token based on the tokens that came before it.

It calculates probabilities for possible next tokens and selects one using its decoding strategy.

This is conceptually related to classification over a vocabulary, but language modelling is a specialised prediction task.

---

## 6. Underfitting, Overfitting and Generalisation

⭐ **Extremely important interview topic**

A good machine learning model should learn useful patterns instead of simply memorising training examples.

### Underfitting

Underfitting happens when a model is too simple to learn important patterns in the training data.

It performs poorly on both training and unseen data.

Example: A house-price model that predicts the same price for every house, regardless of its size or location.

**How to reduce underfitting:**
- Use a more suitable model.
- Add useful features.
- Reduce excessive regularisation.
- Train the model appropriately.

### Overfitting

Overfitting happens when a model learns the training data too closely, including noise and unnecessary details.

It performs very well on training data but poorly on unseen data.

Example: A student memorises practice questions but cannot solve new questions testing the same concepts.

**How to reduce overfitting:**
- Collect more representative training data.
- Use a simpler model.
- Apply regularisation.
- Use early stopping.
- Use cross-validation during model selection.
- Apply dropout in suitable neural networks.

### Good Fit

A good fit means the model learns useful patterns without being too simple or memorising the training data.

### Generalisation

Generalisation is a model's ability to perform well on new data that it has not seen during training.

It is one of the main goals of machine learning.

### Comparison

| Situation | Training performance | Validation performance |
|---|---|---|
| Underfitting | Poor | Poor |
| Good fit | Good | Good |
| Overfitting | Very good | Poor |

---

## 7. Bias and Variance

⭐ **Important interview topic**

Bias and variance help explain why a machine learning model may make poor predictions.

### Bias

Bias is the error caused by overly simple assumptions in a model.

A model with high bias may fail to capture important relationships in the data.

High bias is commonly associated with underfitting.

### Variance

Variance describes how sensitive a model is to changes in the training data.

A model with high variance may learn details specific to its training examples and perform poorly on new data.

High variance is commonly associated with overfitting.

### Bias-Variance Trade-off

It is the balance between building a model that is flexible enough to learn useful patterns and preventing it from becoming too sensitive to training data.

- Too simple: High bias.
- Too complex: High variance.
- Good balance: Better generalisation.

---

## 8. How Do We Evaluate a Machine Learning Model?

⭐ **Very important interview topic**

After training a model, we evaluate how well it performs.

The evaluation metrics depend on the type of problem.

### 8.1 Accuracy

Accuracy measures the percentage of predictions that are correct.

`Accuracy = Correct Predictions / Total Predictions`

Example: If a model makes 100 predictions and gets 90 correct, its accuracy is 90%.

**Limitation:** Accuracy can be misleading when the dataset is imbalanced.

For example, if 95 out of 100 transactions are genuine and only 5 are fraudulent, a model predicting every transaction as genuine gets 95% accuracy but fails to detect fraud.

### 8.2 Confusion Matrix

A confusion matrix helps us understand the predictions made by a classification model.

| Term | Meaning |
|---|---|
| True Positive (TP) | Predicted positive, actual positive |
| True Negative (TN) | Predicted negative, actual negative |
| False Positive (FP) | Predicted positive, actual negative |
| False Negative (FN) | Predicted negative, actual positive |

Example: In fraud detection:

- TP: Fraud correctly identified.
- TN: Genuine transaction correctly identified.
- FP: Genuine transaction incorrectly flagged as fraud.
- FN: Fraudulent transaction incorrectly marked as genuine.

### 8.3 Precision

⭐ **Important interview topic**

Precision tells us: Out of all the examples predicted as positive, how many were actually positive?

`Precision = TP / (TP + FP)`

High precision means fewer false positives.

Example: In spam detection, high precision means most emails marked as spam really are spam.

### 8.4 Recall

⭐ **Important interview topic**

Recall tells us: Out of all the actual positive examples, how many did the model correctly identify?

`Recall = TP / (TP + FN)`

High recall means fewer false negatives.

Example: In fraud detection, high recall means the system identifies a large proportion of fraudulent transactions.

### 8.5 F1-Score

⭐ **Important interview topic**

F1-score combines precision and recall using their harmonic mean.

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

It is useful when we want to balance precision and recall, especially with imbalanced datasets.

### Precision vs Recall

| Precision | Recall |
|---|---|
| Focuses on false positives | Focuses on false negatives |
| Of predicted positives, how many were correct? | Of actual positives, how many were found? |
| Useful when false alarms are costly | Useful when missing positive cases is costly |

### 8.6 Mean Absolute Error (MAE)

MAE is a regression metric that measures the average absolute difference between predicted and actual values.

`MAE = Average of |Actual Value - Predicted Value|`

Example: If a model predicts house prices, MAE tells us the average size of its prediction error in the same units as the price.

A lower MAE generally indicates better predictions.

---

## 9. Parameters vs Hyperparameters

⭐ **Important interview topic**

These two terms are often confused.

### Parameters

Parameters are values learned automatically by a model during training.

Examples:
- Weights.
- Biases.

### Hyperparameters

Hyperparameters are settings chosen before or during model development that control how the model is trained or structured.

Examples:
- Learning rate.
- Number of epochs.
- Batch size.
- Maximum depth of a decision tree.

### Comparison

| Parameters | Hyperparameters |
|---|---|
| Learned from training data | Set by the developer or selected through tuning |
| Updated during training | Control the training process or model structure |
| Example: Weights and biases | Example: Learning rate and tree depth |

**Remember:** Parameters are learned; hyperparameters are configured.

---

## 10. Training vs Inference

⭐ **Important interview topic**

Training and inference are two different stages of using a machine learning model.

### Training

Training is the process of teaching a model using data.

- The model receives training examples.
- It makes predictions.
- Its loss is calculated.
- Its parameters are updated.

### Inference

Inference is the process of using an already-trained model to make predictions on new input data.

- The trained model receives new input.
- It uses its learned parameters.
- It produces an output.
- Its parameters are generally not updated.

### Example

For a spam detection model:

- **Training:** The model learns from labelled spam and genuine emails.
- **Inference:** The trained model receives a new email and predicts whether it is spam.

### Comparison

| Training | Inference |
|---|---|
| Model learns from data | Model uses what it has learned |
| Parameters are updated | Parameters are generally not updated |
| Uses training data | Uses new input data |
| Usually more computationally expensive | Often faster than training |

When we use an existing LLM through an API, we are generally performing inference rather than training the model.

---

## 11. Practical Demonstration: Understanding Overfitting

We will use a small Python experiment to observe how model complexity affects performance.

The experiment uses a **Decision Tree Classifier**.

A decision tree learns rules by splitting data into smaller groups.

We will compare three decision trees:

1. Shallow tree with maximum depth of 2.
2. Medium tree with maximum depth of 5.
3. Unrestricted tree with no specified maximum depth.

We will compare their training and testing accuracy.

### What should we observe?

- A shallow tree may underfit because it cannot capture enough patterns.
- A deeper tree can learn more complex patterns.
- An unrestricted tree may achieve very high training accuracy but perform worse on test data.

The exact results depend on the generated dataset and model settings.

### Files

The experiment is available in `overfitting_demo.py`.

Install the required libraries:

`pip install -r requirements.txt`

Run the experiment:

`python overfitting_demo.py`

Read the code comments to understand how the dataset is generated, how the model is trained and how accuracy is calculated.

---

## 12. Interview Revision Questions

⭐ **High-priority questions**

**1. What is machine learning?**

Machine learning is a branch of AI in which computers learn patterns from data to make predictions or decisions without being explicitly programmed for every situation.

**2. How does a machine learning model learn?**

It makes predictions, calculates loss, updates its parameters using an optimisation algorithm and repeats the process to improve predictions.

**3. What is the difference between a parameter and a hyperparameter?**

Parameters are learned during training, while hyperparameters are settings chosen to control the model or its training process.

**4. What is the difference between training, validation and test data?**

Training data teaches the model, validation data helps select model settings, and test data evaluates the final model.

**5. What is overfitting?**

Overfitting occurs when a model learns training data too closely and performs poorly on unseen data.

**6. How can overfitting be reduced?**

By using more representative data, simpler models, regularisation, early stopping and cross-validation during model selection.

**7. What is the difference between classification and regression?**

Classification predicts categories, while regression predicts numerical values.

**8. What is the difference between precision and recall?**

Precision focuses on how many predicted positives are correct. Recall focuses on how many actual positives are identified.

**9. Why can accuracy be misleading?**

In imbalanced datasets, a model can achieve high accuracy by predicting the majority class while failing to identify the minority class.

**10. What is data leakage?**

Data leakage occurs when information that should not be available during training is used, resulting in unrealistically good evaluation results.

**11. What is gradient descent?**

Gradient descent is an optimisation algorithm that updates model parameters in a direction that reduces the loss.

**12. What is generalisation?**

Generalisation is the ability of a model to perform well on new, unseen data.

**13. What is cross-validation?**

Cross-validation evaluates a model using multiple data splits to get a more reliable estimate of its performance.

**14. What is the difference between training and inference?**

Training is when a model learns patterns from data. Inference is when an already-trained model uses those patterns to generate predictions.

---

## 13. Quick Revision

| Concept | Remember |
|---|---|
| Model | Learns patterns and makes predictions |
| Parameters | Values learned during training |
| Hyperparameters | Settings configured for the model |
| Features | Input variables |
| Labels | Correct outputs |
| Loss | Measures prediction error |
| Gradient Descent | Reduces loss by updating parameters |
| Training Set | Used to teach the model |
| Validation Set | Used for model selection and tuning |
| Test Set | Used for final evaluation |
| Data Leakage | Unwanted information enters training or evaluation |
| Classification | Predicts categories |
| Regression | Predicts numerical values |
| Underfitting | Model is too simple |
| Overfitting | Model memorises training data too closely |
| Generalisation | Performs well on unseen data |
| Precision | Focuses on false positives |
| Recall | Focuses on false negatives |
| F1-Score | Balances precision and recall |
| MAE | Average absolute prediction error |
| Training | Model learns |
| Inference | Model predicts |

**The main goal of machine learning is not to memorise training data, but to learn patterns that generalise to new data.**

---

## Further Reading

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [Scikit-learn: Supervised Learning](https://scikit-learn.org/stable/supervised_learning.html)
- [Scikit-learn: Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
