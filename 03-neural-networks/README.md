# Step 3: Neural Networks

Neural Networks are a fundamental part of Deep Learning. They are used in applications such as image recognition, speech recognition, natural language processing and Generative AI.

In this chapter, we will understand how neural networks are structured, how they process information, how they learn from errors and how different types of neural networks are used.

The goal is to understand the basic working of neural networks and build a foundation for learning Transformers and LLMs.

---

## 1. What Is a Neural Network?

⭐ **Very important interview topic**

A neural network is a machine learning model inspired by the way biological neurons communicate. It consists of interconnected units called **neurons**, organised into layers, that learn patterns from data.

Unlike traditional machine learning models that may rely on manually selected features, neural networks can learn useful representations and complex relationships directly from data.

For example, consider an image recognition system that identifies whether an image contains a cat or a dog.

A neural network can learn to recognise:
- Basic patterns such as edges and colours.
- More complex patterns such as shapes and textures.
- Higher-level patterns such as ears, eyes and faces.

By combining these learned patterns, the network can make a final prediction.

Neural networks are the foundation of Deep Learning. Networks with multiple hidden layers are commonly referred to as deep neural networks.

---

## 2. What Is an Artificial Neuron?

⭐ **Very important interview topic**

An artificial neuron is the basic building block of a neural network.

It receives one or more inputs, assigns importance to them using weights, adds a bias, and passes the result through an activation function to produce an output.

A simplified representation is:

`Output = Activation Function (Weighted Sum + Bias)`

For example:

`Output = f(w1*x1 + w2*x2 + b)`

Where:

- `x1, x2` are input values.
- `w1, w2` are weights.
- `b` is the bias.
- `f` is the activation function.

### Important components

**Inputs:** The information received by a neuron.

**Weights:** Values that determine how important each input is to the neuron's output. Higher weights give an input more influence, depending on its sign and the other parameters.

**Bias:** An additional learnable value that helps the neuron adjust its output independently of the inputs.

**Activation function:** A function applied to the weighted sum to introduce non-linearity.

During training, the network learns suitable weights and biases to improve its predictions.

---

## 3. What Are Weights and Biases?

⭐ **Important interview topic**

Weights and biases are parameters that a neural network learns during training.

### Weights

Weights determine how strongly one input influences a neuron's output.

For example, in a house-price prediction model, house size and location may have different levels of influence on the predicted price. The network learns weights to represent these relationships.

### Bias

Bias is an additional value added to the weighted sum. It helps the neuron adjust its output even when the input values are zero.

### Difference

| Weights | Bias |
|---|---|
| Control the influence of inputs | Shifts the neuron's output |
| Associated with input connections | Added to the weighted sum |
| Learned during training | Learned during training |

Both weights and biases are updated during training to reduce prediction errors.

---

## 4. What Is an Activation Function?

⭐ **Very important interview topic**

An activation function determines the output of a neuron after the weighted sum and bias have been calculated.

Its main purpose is to introduce **non-linearity** into a neural network.

Without non-linear activation functions, stacking multiple layers would still behave like a single linear transformation. This would limit the network's ability to learn complex patterns.

### Common activation functions

**1. ReLU (Rectified Linear Unit)**

`ReLU(x) = max(0, x)`

- Returns zero for negative inputs.
- Returns the input itself for positive inputs.
- Commonly used in hidden layers of neural networks.

**2. Sigmoid**

`Sigmoid(x) = 1 / (1 + e^(-x))`

- Converts values into a range between 0 and 1.
- Commonly used in binary classification output layers when a probability is needed.

**3. Softmax**

Softmax converts a set of output scores into probabilities that sum to 1.

It is commonly used in multiclass classification output layers.

### Comparison

| Function | Main use |
|---|---|
| ReLU | Commonly used in hidden layers |
| Sigmoid | Binary classification output |
| Softmax | Multiclass classification output |

The choice of activation function depends on the architecture and the problem being solved.

---

## 5. Layers in a Neural Network

⭐ **Important interview topic**

A neural network consists of neurons arranged in layers.

A typical neural network has three main types of layers.

### 1. Input Layer

Receives the input features and passes them to the next layer.

Example: In house-price prediction, the input layer may receive house size, location and number of bedrooms.

### 2. Hidden Layers

These layers process the information and learn patterns using weights, biases and activation functions.

A network can have one or multiple hidden layers.

### 3. Output Layer

Produces the final prediction.

Examples:
- A numerical house-price prediction.
- A probability that an email is spam.
- Probabilities for multiple image categories.

### Simple architecture

`Input Layer → Hidden Layers → Output Layer`

The number of layers and neurons depends on the complexity of the problem.

---

## 6. How Does a Neural Network Learn?

⭐ **Extremely important interview topic**

A neural network learns by making predictions, measuring errors and updating its parameters to improve performance.

The learning process mainly involves three concepts:

### 1. Forward Propagation

Forward propagation is the process of passing input data through the network to generate an output.

Each neuron:
1. Receives inputs.
2. Multiplies them by weights.
3. Adds a bias.
4. Applies an activation function.
5. Passes the result to the next layer.

The final layer produces the prediction.

### 2. Loss Calculation

The predicted output is compared with the actual output using a loss function.

The loss function measures how far the prediction is from the correct answer.

A lower loss generally indicates a better prediction.

### 3. Backpropagation

Backpropagation is the process of calculating how much each weight and bias contributed to the prediction error.

It uses the chain rule of calculus to calculate gradients and determine how the parameters should change to reduce the loss.

An optimisation algorithm such as gradient descent then uses these gradients to update the parameters.

This process repeats across training iterations so that the network gradually improves.

---

## 7. Backpropagation vs Gradient Descent

⭐ **Very important interview topic**

These two concepts are related, but they perform different jobs.

**Backpropagation** calculates the gradients of the loss with respect to the network's parameters. In simple terms, it tells us how each parameter contributed to the error.

**Gradient Descent** uses those gradients to update the parameters in a direction that reduces the loss.

### Comparison

| Backpropagation | Gradient Descent |
|---|---|
| Calculates gradients | Updates parameters using gradients |
| Uses the chain rule | Uses an optimisation rule |
| Determines how parameters affect loss | Helps reduce the loss |

**Remember:** Backpropagation calculates the gradients; gradient descent uses them to update the parameters.

---

## 8. Epoch, Batch and Iteration

⭐ **Important interview topic**

These terms describe how training data is processed.

**Epoch:** One complete pass through the entire training dataset.

**Batch:** A smaller group of training examples processed together.

**Iteration:** One parameter update step based on a batch of training data.

### Example

Suppose a dataset contains 1,000 training examples and we use a batch size of 100.

- One batch contains 100 examples.
- The model needs 10 batches to process the entire dataset.
- Therefore, one epoch contains 10 iterations if each batch causes one update.

If we train for 5 epochs, the model processes the entire dataset five times.

### Quick comparison

| Term | Meaning |
|---|---|
| Epoch | One complete pass through the dataset |
| Batch | Group of training examples |
| Iteration | One update step using a batch |

---

## 9. What Is Learning Rate?

⭐ **Important interview topic**

Learning rate is a hyperparameter that controls how much the model's parameters are adjusted during each optimisation step.

It determines the step size used when updating parameters.

- **Too high:** The model may overshoot the minimum and fail to converge.
- **Too low:** Training may become very slow and take many iterations.
- **Suitable learning rate:** Helps the model learn efficiently and reach a good solution.

The learning rate is usually selected and tuned during model development.

---

## 10. How Can We Prevent Overfitting in Neural Networks?

⭐ **Important interview topic**

Overfitting occurs when a neural network learns the training data too closely, including noise and unnecessary details, and performs poorly on unseen data.

Some common techniques to reduce overfitting are:

**1. Dropout:** Randomly disables a proportion of neurons during training, helping prevent the network from relying too heavily on particular neurons.

**2. Regularisation:** Adds a penalty to the loss function to discourage excessively large weights and help control model complexity.

**3. Early Stopping:** Stops training when validation performance stops improving, rather than continuing to train unnecessarily.

**4. More Training Data:** More representative data can help the network learn patterns that generalise better.

These techniques help improve the model's ability to perform on unseen data.

---

## 11. Types of Neural Networks

⭐ **Important interview topic**

Different neural network architectures are designed for different kinds of data and tasks.

### 1. Artificial Neural Network (ANN) / Multi-Layer Perceptron (MLP)

A basic feedforward neural network where information moves from the input layer through hidden layers to the output layer.

Used for:
- Classification.
- Regression.
- Structured or tabular data.

### 2. Convolutional Neural Network (CNN)

CNNs are designed mainly for processing images and other grid-like data.

They use convolutional filters to identify patterns such as edges, textures and shapes.

Used for:
- Image classification.
- Object detection.
- Facial recognition.

### 3. Recurrent Neural Network (RNN)

RNNs are designed to process sequential data.

They maintain information from previous steps through a hidden state, making them useful for understanding sequences.

Used for:
- Text processing.
- Time-series prediction.
- Speech-related tasks.

A limitation of traditional RNNs is that they can struggle to learn long-term dependencies.

### 4. Long Short-Term Memory (LSTM)

LSTM is a specialised type of RNN designed to capture longer-term dependencies.

It uses a memory cell and gates to control what information should be retained, updated or forgotten.

### 5. Transformers

Transformers are neural network architectures that use attention mechanisms to process relationships between elements in a sequence.

They are the foundation of most modern LLMs.

Used for:
- Language translation.
- Text generation.
- Question answering.
- Large Language Models.

We will study Transformers and attention in detail in Chapter 05.

### Quick comparison

| Architecture | Common application |
|---|---|
| ANN / MLP | Structured data and general prediction |
| CNN | Images and computer vision |
| RNN | Sequential data |
| LSTM | Sequences with longer-term dependencies |
| Transformer | Language modelling and modern GenAI |

---

## 12. Interview Revision Questions

### ⭐ High-priority questions

**1. What is a neural network, and how does it work?**

A neural network is a machine learning model inspired by biological neurons. It consists of interconnected artificial neurons organised into layers.

The input layer receives data, hidden layers process it, and the output layer generates a prediction. Each neuron performs calculations using weights and biases, followed by an activation function.

During training, the network uses forward propagation to generate predictions and a loss function to measure errors. Backpropagation calculates gradients, and an optimisation algorithm such as gradient descent updates the parameters to reduce the loss.

This process repeats until the network learns useful patterns from the training data.

For example, in image recognition, a neural network can learn to identify edges, shapes and more complex features to classify an image.

**2. What is an artificial neuron?**

An artificial neuron is the basic processing unit of a neural network. It receives inputs, multiplies them by weights, adds a bias and passes the result through an activation function.

Weights determine how strongly each input influences the output, while bias helps adjust the neuron's output. The activation function introduces non-linearity, allowing the network to learn complex relationships.

During training, the network adjusts these weights and biases to reduce prediction errors.

**3. Why are activation functions important?**

Activation functions introduce non-linearity into neural networks. Without them, even a network containing multiple layers would behave like a linear transformation, limiting its ability to learn complex patterns.

For example, ReLU is commonly used in hidden layers because it is simple and computationally efficient. Sigmoid is often used for binary classification outputs, while Softmax is commonly used for multiclass classification.

The choice depends on the architecture and task.

**4. What is the difference between forward propagation and backpropagation?**

Forward propagation moves input data through the neural network to generate a prediction. Each layer processes the information using weights, biases and activation functions.

Backpropagation works in the opposite direction. It starts from the loss and calculates gradients that show how each parameter contributed to the prediction error.

These gradients are then used by an optimisation algorithm to update the network's parameters. Both processes are essential during neural network training.

**5. What is the difference between backpropagation and gradient descent?**

Backpropagation calculates the gradients of the loss with respect to the network's weights and biases. It tells us how changing each parameter affects the loss.

Gradient descent uses these gradients to update the parameters in a direction that reduces the loss.

In simple terms, backpropagation calculates how the parameters should change, while gradient descent performs the updates.

**6. What are weights and biases in a neural network?**

Weights determine the influence of different inputs on a neuron's output. A larger weight magnitude generally means that the corresponding input has more influence, although the sign of the weight also matters.

Bias is an additional learnable value added to the weighted sum. It allows the neuron to adjust its output independently of the input values.

Both are learned during training through backpropagation and optimisation.

**7. What is the difference between an epoch, batch and iteration?**

An epoch represents one complete pass through the training dataset. A batch is a smaller group of examples processed together, and an iteration is one parameter update step based on a batch.

For example, if we have 1,000 examples and a batch size of 100, the model processes 10 batches in one epoch. If each batch produces one update, that means 10 iterations per epoch.

**8. What happens if the learning rate is too high or too low?**

The learning rate controls the size of parameter updates during training.

If it is too high, the model may overshoot the minimum of the loss function and fail to converge. If it is too low, training may take a very long time because parameter updates are very small.

A suitable learning rate helps the model learn efficiently and reach a good solution.

**9. What is the difference between CNN, RNN and Transformers?**

CNNs are mainly designed for image and spatial data. They use convolutional filters to identify local patterns such as edges and shapes.

RNNs process sequential data and maintain information from previous steps using hidden states. LSTMs improve traditional RNNs by handling longer-term dependencies.

Transformers use attention mechanisms to capture relationships between elements in a sequence and allow much more parallel processing during training.

Transformers are especially important because they form the foundation of most modern LLMs.

**10. What is dropout?**

Dropout is a regularisation technique used to reduce overfitting in neural networks. During training, it randomly disables a proportion of neurons so the network does not become too dependent on particular neurons.

This encourages the network to learn more robust patterns. During inference, dropout is disabled and the full network is used.

**11. Why are Transformers important in Generative AI?**

Transformers are important because they use attention mechanisms to understand relationships between different tokens in a sequence.

Unlike traditional recurrent networks that process sequences step by step, Transformers can process many tokens in parallel during training.

This architecture makes it possible to train large language models on huge amounts of text and capture complex language relationships.

Models such as GPT use Transformer-based architectures for language generation.

---

## 13. Quick Revision

| Concept | Remember |
|---|---|
| Neural Network | Model made of interconnected neurons |
| Neuron | Basic processing unit |
| Weights | Control input influence |
| Bias | Helps adjust the output |
| Activation Function | Introduces non-linearity |
| Input Layer | Receives data |
| Hidden Layers | Learn patterns |
| Output Layer | Produces prediction |
| Forward Propagation | Generates predictions |
| Loss Function | Measures prediction error |
| Backpropagation | Calculates gradients |
| Gradient Descent | Updates parameters |
| Epoch | One pass through the dataset |
| Batch | Group of training examples |
| Iteration | One update step |
| Learning Rate | Controls update size |
| Dropout | Helps prevent overfitting |
| CNN | Commonly used for images |
| RNN | Processes sequential data |
| LSTM | Captures longer-term dependencies |
| Transformer | Uses attention to process sequences |

**Remember:** Neural networks learn by adjusting weights and biases. Forward propagation produces predictions, backpropagation calculates gradients, and optimisation updates the parameters to reduce errors.

---

## Further Reading

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [DeepLearning.AI](https://www.deeplearning.ai/)
- [PyTorch: Neural Networks](https://pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html)
- [TensorFlow: Basic Classification](https://www.tensorflow.org/tutorials/keras/classification)