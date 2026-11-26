
# Step 2: Machine Learning Fundamentals

Machine Learning (ML) is a branch of Artificial Intelligence in which computers learn patterns from data and use those patterns to make predictions or decisions.

In this chapter, we will understand what a machine learning model is, how it learns, how we measure its performance, and why a model can perform well during training but poorly on new data.

The goal is to understand the concepts behind machine learning rather than just memorise definitions.

---

## 1. What Is a Machine Learning Model?

⭐ **Important interview topic**

A machine learning model is a mathematical function that learns patterns from data and uses those patterns to produce predictions.

Think of a model as a system that receives some input and produces an output.

For example, imagine building a model that predicts the price of a house.

The model receives information such as:
- Size of the house
- Number of bedrooms
- Location
- Age of the property

It uses these inputs to estimate the house price.

### A simple mathematical example

Suppose we want to predict a house's price using only its size.

We can represent the relationship using:

`price = w × size + b`

Where:

- `size` is the input.
- `w` is the weight, which controls how strongly size affects the price.
- `b` is the bias, which shifts the prediction up or down.
- `price` is the model's predicted output.

The values of `w` and `b` are called **parameters**.

At the beginning, the model may not know the correct values of these parameters. During training, it learns values that help it make better predictions.

Real-world models can have thousands, millions, or even billions of parameters. The equation above is just a simple example to understand the idea.

---

## 2. How Does a Machine Learning Model Learn?

⭐ **Very important interview topic**

A model learns by looking at examples, making predictions, measuring its mistakes, and adjusting its parameters to reduce those mistakes.

This process is called **training**.

Let's understand it step by step.

### Step 1: Give the model training data

Suppose we have a dataset containing house sizes and their actual prices.

| House size | Actual price |
|---|---:|
| 1,000 sq. ft. | ₹40 lakh |
| 1,500 sq. ft. | ₹60 lakh |
| 2,000 sq. ft. | ₹80 lakh |

The model receives the input features and learns from the examples.

### Step 2: Make a prediction

The model uses its current parameters to predict an output.

For example, it may predict ₹50 lakh for a house whose actual price is ₹60 lakh.

### Step 3: Calculate the error

The model's prediction is compared with the actual answer.

The difference between what the model predicts and the correct answer is called the **prediction error**.

A mathematical function called a **loss function** measures how wrong the model's predictions are.

A smaller loss generally means the predictions are closer to the correct answers.

### Step 4: Update the parameters

The model adjusts its parameters to reduce the loss.

One commonly used optimisation method is **gradient descent**.

Gradient descent calculates how changing the parameters affects the loss and moves them in a direction that reduces it.

Imagine standing on a hill and trying to reach the lowest point. You take small steps downhill. Gradient descent follows a similar idea, but instead of moving physically, it updates mathematical parameters.

### Step 5: Repeat the process

The model repeats these steps many times:

1. Make predictions.
2. Calculate the loss.
3. Update parameters.
4. Make better predictions.

Over time, the model can learn patterns that help it predict outputs more accurately.

### Important terms

- **Training:** The process through which a model learns patterns from data.
- **Loss function:** A mathematical function that measures prediction errors.
- **Optimisation:** The process of adjusting model parameters to reduce loss.
- **Gradient descent:** An optimisation algorithm that updates parameters in a direction that reduces loss.
- **Parameters:** Values learned by the model during training.

---

## 3. Features and Labels

⭐ **Important interview topic**

Machine learning models learn from data. Two important parts of a supervised learning dataset are features and labels.

### Features

Features are the input variables that a model uses to make a prediction.

For a house-price prediction model, features could include:

- House size
- Number of bedrooms
- Number of bathrooms
- Location

### Labels

A label is the correct output that the model is expected to predict.

For a house-price prediction model, the label is the actual house price.

Another example is email spam detection:

- Features: Words in the email, sender information, and other email characteristics.
- Label: Spam or Not Spam.

The model learns relationships between the features and their corresponding labels.

In many real-world datasets, the data must first be converted into numerical representations because machine learning algorithms generally work with numbers.

For example, text may be converted into numerical vectors, and categories may be encoded into numerical values.

---

## 4. Training, Validation and Test Data

⭐ **Very important interview topic**

A dataset is commonly divided into three parts: training data, validation data, and test data.

We do this to understand whether a model has actually learned useful patterns or has simply memorised the training examples.

### 1. Training set

The training set is used to teach the model.

The model learns patterns and adjusts its parameters using this data.

### 2. Validation set

The validation set is used during model development to evaluate performance and make decisions.

For example, we can use it to:
- Compare different models.
- Choose model settings.
- Decide how complex a model should be.
- Detect overfitting.

The validation set helps us make development decisions without using the final test set.

### 3. Test set

The test set is used for the final evaluation of the model.

It contains examples the model has not used for training or model selection.

It gives us an estimate of how well the model may perform on new, unseen data.

### Example split

A common split is:

- 70% training data
- 15% validation data
- 15% test data

These percentages are examples, not fixed rules. The correct split depends on the dataset and problem.

### Why is this separation important?

Imagine studying for an exam using practice questions and then testing yourself using completely new questions.

If you only perform well on questions you have memorised, it does not necessarily mean you understand the subject.

Similarly, a model should perform well on unseen data, not just on its training examples.

**Data leakage:** Data leakage happens when information that would not legitimately be available during training is used to train or evaluate a model. It can make performance appear better than it really is.

For example, using test-set information while selecting model settings makes the final test result unreliable.

---

## 5. Classification vs Regression

⭐ **Very important interview topic**

Classification and regression are two common types of supervised machine learning problems.

The main difference is the kind of output the model predicts.

### Classification

Classification is used when the model predicts a category or class.

Examples:

- Email: Spam or Not Spam
- Transaction: Fraudulent or Genuine
- Image: Cat, Dog or Bird
- Customer: Will leave or Will stay

The output belongs to a class or category.

Classification can be:
- **Binary classification:** Two possible classes, such as Spam and Not Spam.
- **Multiclass classification:** More than two possible classes, such as Cat, Dog and Bird.

### Regression

Regression is used when the model predicts a numerical value.

Examples:

- Predicting house prices.
- Predicting temperature.
- Predicting monthly sales.
- Predicting delivery time.

The output is a numerical quantity.

### Comparison

| Classification | Regression |
|---|---|
| Predicts categories | Predicts numerical values |
| Output is a class or label | Output is a continuous numerical value |
| Example: Spam or Not Spam | Example: House price |
| Common metric: Accuracy, F1 | Common metric: MAE, RMSE |

### How does this relate to LLMs?

An LLM predicts the next token based on the tokens that came before it.

It calculates probabilities for possible next tokens and selects one according to its decoding strategy.

This can be viewed as a classification-like prediction over a vocabulary of possible tokens. However, language modelling is a specialised task and is not identical to ordinary classification.

---

## 6. Underfitting, Overfitting and Generalisation

⭐ **Extremely important interview topic**

A model should not simply memorise its training data. It should learn patterns that also work on new, unseen data.

Three important concepts help us understand model performance: underfitting, overfitting and generalisation.

### Underfitting

Underfitting happens when a model is too simple to learn the important patterns in the training data.

As a result, it performs poorly on both training data and unseen data.

Example:

Imagine trying to predict house prices using a model that assumes every house has exactly the same price.

The model is too simple to capture the relationship between house size, location and price.

**How to reduce underfitting:**
- Use a more suitable or powerful model.
- Add useful features.
- Reduce excessive regularisation.
- Train the model appropriately.

### Overfitting

Overfitting happens when a model learns the training data too closely, including noise and unimportant details.

It performs very well on training data but poorly on new, unseen data.

Example:

Imagine a student who memorises every practice question but cannot solve a new question that tests the same concept differently.

The student has memorised examples rather than learned the underlying idea.

A machine learning model can behave in a similar way.

**How to reduce overfitting:**
- Collect more representative training data.
- Use a simpler model.
- Apply regularisation.
- Use early stopping.
- Use cross-validation during model selection.
- Apply dropout in suitable neural network models.

### Good fit

A good fit means the model has learned useful patterns without being too simple or memorising the training data.

It should perform well on both training data and unseen data.

### Generalisation

Generalisation is a model's ability to perform well on new data that it has not seen during training.

This is one of the main goals of machine learning.

A model that memorises training examples but fails on new examples has poor generalisation.

### How can we identify underfitting and overfitting?

| Situation | Training performance | Validation performance |
|---|---|---|
| Underfitting | Poor | Poor |
| Good fit | Good | Good |
| Overfitting | Very good | Poor |

The difference between training and validation performance is useful for diagnosing model behaviour.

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

A model with high variance may learn details specific to its training examples. Small changes in the training data can lead to significantly different models.

High variance is commonly associated with overfitting.

### Bias-variance trade-off

The bias-variance trade-off is the balance between building a model that is flexible enough to learn useful patterns and preventing it from becoming too sensitive to the training data.

- A model that is too simple may have high bias.
- A model that is too complex may have high variance.
- A well-chosen model aims to balance both.

The goal is to achieve good performance on unseen data.

---

## 8. How Do We Evaluate a Machine Learning Model?

⭐ **Very important interview topic**

After training a model, we need to evaluate how well it performs.

The evaluation method depends on the type of problem.

For classification, we commonly use accuracy, precision, recall and F1-score.

For regression, we commonly use metrics such as Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

### 8.1 Accuracy

Accuracy measures the percentage of predictions that are correct.

Formula:

`Accuracy = Correct Predictions / Total Predictions`

Example:

Suppose a model makes 100 predictions and gets 90 correct.

Its accuracy is 90%.

Accuracy is easy to understand, but it can be misleading when the dataset is imbalanced.

For example, suppose 95 out of 100 transactions are genuine and only 5 are fraudulent.

A model that predicts every transaction as genuine will have 95% accuracy, but it will fail to identify any fraud.

This is why we need other evaluation metrics.

### 8.2 Confusion Matrix

A confusion matrix is a table used to understand the predictions made by a classification model.

For binary classification, it contains four outcomes:

| Term | Meaning |
|---|---|
| True Positive (TP) | Model predicts positive, and the actual result is positive |
| True Negative (TN) | Model predicts negative, and the actual result is negative |
| False Positive (FP) | Model predicts positive, but the actual result is negative |
| False Negative (FN) | Model predicts negative, but the actual result is positive |

Example: In a fraud detection system:

- True Positive: A fraudulent transaction is correctly identified as fraud.
- True Negative: A genuine transaction is correctly identified as genuine.
- False Positive: A genuine transaction is incorrectly flagged as fraud.
- False Negative: A fraudulent transaction is incorrectly marked as genuine.

### 8.3 Precision

⭐ **Important interview topic**

Precision tells us:

Out of all the examples the model predicted as positive, how many were actually positive?

Formula:

`Precision = TP / (TP + FP)`

High precision means the model makes fewer false-positive predictions.

Example:

In spam detection, high precision means that most emails marked as spam really are spam.

Precision is especially useful when false positives are costly.

### 8.4 Recall

⭐ **Important interview topic**

Recall tells us:

Out of all the examples that were actually positive, how many did the model correctly identify?

Formula:

`Recall = TP / (TP + FN)`

High recall means the model misses fewer actual positive cases.

Example:

In fraud detection, high recall means the system identifies a large proportion of fraudulent transactions.

Recall is especially useful when false negatives are costly.

### 8.5 F1-score

⭐ **Important interview topic**

F1-score combines precision and recall into a single metric using their harmonic mean.

Formula:

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

F1-score is useful when we want to consider both false positives and false negatives, especially with imbalanced datasets.

### Precision vs Recall

| Precision | Recall |
|---|---|
| Focuses on false positives | Focuses on false negatives |
| Of predicted positives, how many were correct? | Of actual positives, how many were found? |
| Useful when false alarms are costly | Useful when missing positive cases is costly |

The best metric depends on the problem. Accuracy, precision, recall and F1-score should not be selected without understanding the consequences of different prediction errors.

### 8.6 Mean Absolute Error (MAE)

MAE is a regression metric that measures the average absolute difference between predicted values and actual values.

Formula:

`MAE = Average of |Actual Value - Predicted Value|`

Example:

If a model predicts house prices, MAE tells us the average size of its prediction error in the same units as the house price.

A lower MAE generally indicates better predictions.

Unlike accuracy, MAE is used for numerical prediction problems.

---

## 9. Training vs Inference

⭐ **Important interview topic**

Training and inference are two different stages of using a machine learning model.

### Training

Training is the process of teaching a model using data.

During training:
- The model receives training examples.
- It makes predictions.
- Its loss is calculated.
- Its parameters are updated.
- The process repeats to improve performance.

Training can require significant computing resources, depending on the model and dataset.

### Inference

Inference is the process of using an already-trained model to make predictions on new input data.

During inference:
- The trained model receives new input.
- It uses its learned parameters.
- It produces a prediction or output.
- Its parameters are generally not updated.

### Example

Suppose we train a model to identify spam emails.

- Training: The model learns from labelled examples of spam and genuine emails.
- Inference: The trained model receives a new email and predicts whether it is spam.

### Training vs Inference

| Training | Inference |
|---|---|
| Model learns from data | Model uses what it has learned |
| Parameters are updated | Parameters are generally not updated |
| Uses training data | Uses new input data |
| Usually more computationally expensive | Often faster than training |

When we use an existing LLM through an API, we are generally performing inference rather than training the model.

---

## 10. Practical Demonstration: Understanding Overfitting

We will use a small Python experiment to observe how model complexity affects performance.

The experiment uses a Decision Tree Classifier.

A decision tree learns rules by splitting data into smaller groups. A shallow tree has fewer decision rules, while a very deep tree can learn highly specific patterns from the training data.

We will compare three decision trees:

1. A shallow tree with a maximum depth of 2.
2. A medium tree with a maximum depth of 5.
3. An unrestricted tree with no specified maximum depth.

We will compare their training and testing accuracy.

### What should we observe?

- A shallow tree may underfit because it cannot capture enough patterns.
- A deeper tree may learn the training data more closely.
- An unrestricted tree may achieve very high training accuracy but perform worse on test data.

The exact results depend on the generated dataset and the model settings.

### Files

The experiment is in `overfitting_demo.py`.

To install the required libraries:

`pip install -r requirements.txt`

To run the experiment:

`python overfitting_demo.py`

Read the code comments to understand how the dataset is generated, how the model is trained, and how accuracy is calculated.

---

## 11. Key Takeaways

- A machine learning model learns patterns from data and uses them to make predictions.
- Parameters are learned during training.
- A loss function measures how wrong predictions are.
- Gradient descent is an optimisation method used to reduce loss.
- Features are inputs; labels are the correct outputs in supervised learning.
- Training data teaches the model, validation data supports model selection, and test data provides final evaluation.
- Classification predicts categories, while regression predicts numerical values.
- Underfitting means the model has not learned enough; overfitting means it has learned the training data too closely.
- Generalisation means performing well on new, unseen data.
- Bias and variance help explain model errors and model complexity.
- Accuracy, precision, recall and F1-score are classification metrics.
- MAE is a regression metric.
- Training teaches a model; inference uses the trained model to make predictions.

The most important goal in machine learning is not to memorise training data. It is to learn patterns that generalise to new data.

---

## Further Reading

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [Scikit-learn: Supervised Learning](https://scikit-learn.org/stable/supervised_learning.html)
- [Scikit-learn: Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
