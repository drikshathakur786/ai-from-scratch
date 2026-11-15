# AI Foundations: From Artificial Intelligence to Large Language Models

A beginner-friendly introduction to the ideas behind modern AI.

> **Where this chapter fits:** This is the first chapter of a nine-part AI/ML learning roadmap. It introduces the vocabulary and relationships between AI, machine learning, deep learning, generative AI and large language models. Later chapters will explain model training, evaluation, neural-network mathematics, tokens, embeddings, Transformers, RAG and deployment in greater depth.

## Learning objectives

By the end of this chapter, you should be able to:

- Explain what Artificial Intelligence means and identify examples of AI.
- Distinguish rule-based systems from systems that learn from data.
- Explain Machine Learning and its three major learning approaches.
- Describe how Deep Learning relates to Machine Learning.
- Explain the difference between discriminative and generative models.
- Describe what an LLM is and, at a high level, how it generates text.
- Use important vocabulary such as model, data, training, inference, parameter, prompt and hallucination.
- Run a small Python experiment comparing a hand-written spam rule with a machine-learning classifier.

---

## 1. What is Artificial Intelligence?

**Artificial Intelligence (AI)** is the broad field of computer science concerned with building systems that perform tasks commonly associated with human intelligence. These tasks include recognising patterns, understanding language, making predictions, solving problems, planning and supporting decisions.

AI is not one single algorithm or product. It is an umbrella term for many approaches to building intelligent systems.

### Everyday examples

- **Face recognition:** A phone identifies a face to unlock the device.
- **Navigation:** A maps application estimates routes using road, traffic and location information.
- **Recommendations:** A shopping or streaming service suggests items based on user activity.
- **Language tools:** A translation system converts a sentence from one language to another.
- **Game-playing systems:** A program evaluates possible moves in a game such as chess.

These examples do not all work in the same way. Some use learned models; others may use rules, search algorithms or a combination of techniques.

### Narrow AI, Artificial General Intelligence and Superintelligence

AI is often described in three broad capability categories:

**Narrow AI (ANI)** is designed to perform a particular task or a limited group of tasks. A face-recognition system, a route planner and a text-generation assistant are examples of narrow AI. A system may be impressive at its task without having general human intelligence.

**Artificial General Intelligence (AGI)** is a proposed kind of AI that could learn, reason and perform a broad range of intellectual tasks at a level comparable to humans. It remains a research goal rather than an established, generally available technology.

**Artificial Superintelligence (ASI)** is a hypothetical system that would exceed human abilities across most or all intellectual areas. It is a theoretical idea, not an existing technology.

The practical point for an interview is simple: today's deployed AI products are specialised systems, even when they can perform many different tasks.

---

## 2. Rule-based systems: AI without machine learning

Not every AI system learns from examples.

A **rule-based system** follows instructions written by a programmer or domain expert. The system checks whether conditions are met and then performs the corresponding action.

For example:

```python
def rule_based_is_spam(message):
    message = message.lower()
    return "lottery" in message or "free money" in message
```

This program marks a message as spam if it contains either of two exact phrases. The rules are supplied by the programmer; the program has not learned them from data.

Rule-based systems can be useful when the rules are clear, stable and easy to express. However, maintaining them can become difficult when there are many exceptions or when behaviour changes frequently.

For example, spammers can change their wording. A rule that searches only for the word `lottery` may miss a message that says `you have won a prize`.

This leads to an important distinction:

- **Traditional rule-based programming:** A person writes the rules that map inputs to outputs.
- **Machine Learning:** A learning algorithm uses examples to discover patterns that can be applied to new inputs.

AI includes both approaches.

---

## 3. What is Machine Learning?

**Machine Learning (ML)** is a part of AI in which a computer system learns patterns from data and uses those patterns to make predictions, classifications or other decisions.

Instead of writing every decision rule manually, a developer provides examples and chooses a learning method. The algorithm uses the examples to create a model.

### Example: email spam detection

Imagine building a spam filter.

With a rule-based approach, a programmer might write instructions such as:

- If an email contains the phrase `free money`, mark it as spam.
- If an email contains the word `lottery`, mark it as spam.

This is easy to start with, but it can miss new wording and may incorrectly flag legitimate messages.

With a machine-learning approach, we collect many emails and attach a label to each one:

- `spam`
- `not spam`

A learning algorithm examines the examples and identifies patterns that help distinguish the two groups. The resulting model can then classify a new email it has not seen before.

### The basic vocabulary

**Data** is the collection of examples used by a machine-learning system. Data can contain numbers, text, images, audio or other information.

**A model** is the learned mathematical representation of patterns in data. Once created, it can be used to make predictions or generate outputs.

**An algorithm** is the procedure or learning method used to build or train a model. The algorithm is the method; the trained model is the result.

**Training** is the process in which a learning algorithm uses data to build or adjust a model.

**Inference** is the use of an already-trained model on new input to produce a prediction or response.

These terms will be explored in detail in Chapter 2. For now, remember the overall distinction: training is the learning stage; inference is the use stage.

---

## 4. The three major approaches to Machine Learning

Machine-learning systems can be grouped by the way they receive feedback or discover patterns. Three foundational approaches are supervised learning, unsupervised learning and reinforcement learning.

### 4.1 Supervised learning

In **supervised learning**, the training examples include both the input and the correct answer, called a label. The model learns a relationship between the inputs and those known answers.

Think of a student practising with solved examples. Each example includes a question and its correct answer. The student uses those examples to prepare for new questions.

Examples:

- **Spam detection:** Emails are labelled `spam` or `not spam`.
- **House-price prediction:** Property details are paired with known sale prices.
- **Disease classification:** Medical measurements are paired with confirmed categories, subject to appropriate clinical safeguards.

Two common supervised-learning tasks are:

**Classification** predicts a category. Examples include spam/not spam, fraud/not fraud and pass/fail.

**Regression** predicts a numerical value. Examples include a house price, delivery time or temperature.

### 4.2 Unsupervised learning

In **unsupervised learning**, the examples do not come with supplied target labels. The system looks for structure, similarities, groups or unusual patterns in the data.

Imagine a shop that has information about customers' purchases but no pre-existing customer categories. A clustering algorithm may group customers with similar buying behaviour.

Examples:

- Grouping customers by purchasing patterns.
- Grouping news articles by topic.
- Finding unusual activity in a dataset.

A common unsupervised-learning task is **clustering**, in which similar data points are grouped together.

### 4.3 Reinforcement learning

In **reinforcement learning**, an agent learns by interacting with an environment. It takes actions and receives feedback in the form of rewards or penalties. Over time, it learns a strategy, often called a policy, that aims to maximise its total reward.

For example, a game-playing agent may receive a positive reward for winning and a negative reward for losing. It tries different actions and gradually learns which strategy works better.

Reinforcement learning is also relevant to some methods used to refine language-model behaviour with feedback. Human preference feedback can be used in approaches such as Reinforcement Learning from Human Feedback (RLHF), which is discussed in a later chapter.

### Quick comparison

| Approach | What the data or feedback contains | Example |
|---|---|---|
| Supervised learning | Examples with correct labels or target values | Spam classification |
| Unsupervised learning | Examples without supplied target labels | Customer grouping |
| Reinforcement learning | Actions, environment feedback and rewards | Game-playing agent |

---

## 5. Deep Learning

**Deep Learning (DL)** is a part of Machine Learning that uses neural networks with multiple layers to learn patterns from data.

A neural network is made of connected computational units, often called artificial neurons. These units process information and have adjustable numerical values. During training, the network adjusts those values so that it can perform its task more effectively.

At this stage, it is enough to understand the relationship:

**Artificial Intelligence → Machine Learning → Deep Learning**

- AI is the broad field.
- ML is one approach within AI.
- DL is a family of ML methods based on multi-layer neural networks.

### Why did Deep Learning become so important?

Deep learning became especially successful as several developments came together:

1. More digital data became available.
2. GPUs and other hardware made large computations faster.
3. Training methods and neural-network architectures improved.

Deep learning is particularly useful for complex, unstructured information such as images, audio and text. It powers many modern speech-recognition, computer-vision and language systems.

However, deep learning is not automatically the best choice for every problem. For many structured, spreadsheet-like datasets, traditional machine-learning methods can be competitive, simpler and less expensive.

### A brief introduction to neural networks

A basic neural network commonly contains:

- **Input layer:** Receives the data.
- **Hidden layer or layers:** Transform the information and learn patterns.
- **Output layer:** Produces the final prediction or output.

The details of neurons, weights, biases, loss and gradient descent belong in Chapter 3. Here, the main idea is that deep learning uses many connected layers to learn increasingly useful representations of data.

---

## 6. Generative AI

**Generative Artificial Intelligence (Generative AI or GenAI)** refers to AI systems that create new content based on patterns learned from data.

Generated content can include:

- Text, such as explanations, summaries and emails.
- Images, such as illustrations and product concepts.
- Audio, such as generated speech or music.
- Video.
- Computer code.

Examples include a language model drafting a message, an image model creating an illustration from a text description, and a coding assistant suggesting a function.

Generative AI is a capability or family of approaches rather than a simple extra circle that fits perfectly into every AI diagram. Most modern generative systems are built using machine learning and deep learning, but generative AI includes different model architectures and techniques.

### Discriminative models and generative models

A useful way to understand generative AI is to compare it with discriminative modelling.

A **discriminative model** learns to distinguish between categories or predict a target. For example:

- Input: An email.
- Output: `spam` or `not spam`.

A **generative model** learns patterns in data so that it can produce new examples or content. For example:

- Input: An instruction to write a polite email.
- Output: A newly generated email.

| Discriminative modelling | Generative modelling |
|---|---|
| Predicts a label or target | Creates new content or examples |
| Answers questions such as "Which category?" | Answers requests such as "Create something" |
| Example: spam classification | Example: email generation |

The distinction is useful, although generative models can also be used for tasks that look like prediction or classification.

### Common families of generative models

Different model families are suited to different forms of content:

- **Large Language Models (LLMs):** Primarily generate and process text and code.
- **Diffusion models:** Commonly used to generate images and other media by progressively transforming noise into structured output.
- **Generative Adversarial Networks (GANs):** Use two competing networks, a generator and a discriminator, to learn to produce realistic synthetic examples.
- **Variational Autoencoders (VAEs):** Learn a structured representation of data that can be used to generate new examples.
- **Audio-generation models:** Generate or transform speech, music and other audio.

The architectures behind these systems are different. They are grouped here because they can all be used for generative tasks.

---

## 7. Large Language Models (LLMs)

A **Large Language Model (LLM)** is a large machine-learning model, usually based on deep neural networks, trained on extensive text data to process and generate language.

LLMs are used for tasks such as:

- Answering questions.
- Summarising documents.
- Translating text.
- Drafting emails and other content.
- Explaining or generating code.
- Conversational assistance.

Examples of well-known model families include GPT, LLaMA, Gemini, Claude, Mistral and Qwen.

### What does "Large Language Model" mean?

- **Large:** The model may contain a very large number of learned parameters and is trained using extensive data and computation.
- **Language:** It is designed to process and generate human language, although many modern models can also work with code and other modalities.
- **Model:** It is a learned mathematical system that maps input context to output.

### How does an LLM generate text?

Many widely used LLMs generate text autoregressively. This means they repeatedly predict a likely next token based on the context available so far.

A simplified generation process looks like this:

1. A user enters a prompt.
2. The text is converted into tokens.
3. The model processes the token sequence.
4. The model calculates possible next-token scores or probabilities.
5. A decoding method selects a next token.
6. The selected token is added to the context.
7. The process repeats until the model produces an ending condition or reaches a generation limit.

For example:

`The sun rises in the ...`

A likely continuation is:

`east`

The model does not simply look up a fixed sentence. It generates a response one token at a time using patterns learned during training and the context provided.

This is a simplified description of common autoregressive LLMs. Not every language model is trained or used with exactly the same objective or generation procedure.

### Important LLM vocabulary

**Token:** A unit of text processed by a language model. A token may represent a whole word, part of a word, punctuation or another text unit. Tokens are not always the same as words.

**Parameter:** An adjustable numerical value inside a model. Parameters are learned during training and influence how the model processes inputs and produces outputs.

**Prompt:** The input or instruction supplied to a model.

**Completion:** The text generated by the model in response to a prompt. In modern interfaces, the generated text is often simply called the response or output.

**Pre-trained model:** A model that has already undergone an initial training stage on a large dataset. Developers can use it as a starting point rather than training it from scratch.

**Foundation model:** A broadly trained model that can serve as the base for multiple applications or downstream tasks. LLMs are one important kind of foundation model, although foundation models can also work with images, audio and other data.

### Pre-training and fine-tuning: an introductory distinction

**Pre-training** is the initial large-scale learning stage. A language model learns general patterns from large amounts of text.

**Fine-tuning** is additional training that adapts an already pre-trained model to a more specific task, domain or desired behaviour.

These are different from simply calling a model through an API. Using a pre-trained model for inference does not mean that you have trained or fine-tuned it.

---

## 8. Common misconceptions about AI and LLMs

### Misconception 1: AI and ChatGPT are the same thing

They are not. AI is the broad field. ChatGPT is an AI product that uses language models and additional software systems to provide a conversational experience.

### Misconception 2: Every AI system uses Machine Learning

Not necessarily. Rule-based systems and search-based systems can perform AI-related tasks without learning from training examples.

### Misconception 3: Every Machine Learning model is Deep Learning

No. Machine Learning includes many methods that do not use deep neural networks, such as decision trees, linear models and Naive Bayes.

### Misconception 4: An LLM always knows whether its answer is true

An LLM can generate fluent, confident text that is factually incorrect or unsupported. This is commonly called a **hallucination**.

### Misconception 5: An LLM learns permanently from every conversation

A normal request to a deployed model generally uses the model's existing learned parameters to generate a response. The conversation does not automatically retrain or permanently update those parameters. Any training or updating is a separate process.

### Misconception 6: More data always means a better model

Data quality, relevance, diversity, representation and fairness matter. Large amounts of incorrect, irrelevant or biased data can lead to poor results.

### Misconception 7: Generative AI always copies its training examples

Generative models learn patterns from training data and generate outputs using those learned patterns. Their outputs are not necessarily direct copies, although memorisation and reproduction of training material can occur and must be considered.

---

## 9. A practical experiment: rules versus machine learning

The file `spam_demo.py` in this folder demonstrates two approaches to a small spam-detection task.

### What the experiment does

It compares:

1. A hand-written rule that checks whether a message contains the phrases `lottery` or `free money`.
2. A machine-learning classifier trained on example messages labelled as spam or not spam.

The machine-learning version uses two scikit-learn tools:

- **CountVectorizer:** Converts text into numerical word-count features.
- **MultinomialNB:** A Naive Bayes classifier commonly used as a simple baseline for discrete text features.

### Set up and run

You need Python 3 installed.

Open a terminal in this folder and run:

```bash
python3 -m pip install -r requirements.txt
python3 spam_demo.py
```

Alternatively, install the dependency directly:

```bash
python3 -m pip install scikit-learn
```

### Understanding the code

The `rule_based_is_spam()` function is the rule-based approach. It checks for two phrases chosen by the programmer.

The `messages` list contains the example emails used for learning. The `labels` list contains the correct category for each email:

- `1` means spam.
- `0` means not spam.

`CountVectorizer` learns a vocabulary from the training messages and converts each message into a numerical representation. Machine-learning algorithms work with numerical features rather than raw sentences.

`fit_transform()` learns the vocabulary and transforms the training messages into feature vectors.

`MultinomialNB()` creates the classifier. Calling `model.fit(X, labels)` trains it using the feature vectors and their labels.

The final loop tests both approaches on new messages. The rule checks its two phrases. The trained classifier receives numerical features created with `vectorizer.transform()` and predicts a label with `model.predict()`.

### What should you observe?

The rule-based approach only recognises the exact phrases written into the function. It does not learn alternative patterns.

The machine-learning model can use combinations of words it encountered in its labelled examples. It may recognise signals such as `free`, `claim` or `click` even when the exact hand-written phrase is absent.

The dataset is intentionally tiny so the code is easy to understand. It is not a reliable real-world spam filter. Results can be wrong because the model has very few examples, the vocabulary is limited and the examples do not represent the full variety of real emails.

The purpose is to understand the difference between manually writing a rule and learning a pattern from examples—not to build a production spam detector.

---

## 10. Connecting these ideas to a real application

An AI application does not always need to train its own model.

For example, an application can use a pre-trained LLM through an API:

1. The user enters information into the application.
2. The application prepares a prompt and sends a request to a model provider.
3. The provider runs inference using an available pre-trained model.
4. The model returns generated text.
5. The application processes and displays the response.

### Example: HireReady

In HireReady, the LLaMA model was accessed through Groq. The application used an existing pre-trained model rather than training a large language model from scratch.

This illustrates an important distinction in practical AI engineering:

- **Model development:** Creating or training the model itself.
- **Model integration:** Connecting an existing model to an application.
- **Application engineering:** Building the interface, input handling, prompts, output handling, error handling and user experience around the model.

Using a pre-trained model through an API is a legitimate way to build an AI-powered product. Be precise when describing your contribution: API integration and inference are not the same as training or fine-tuning.

---

## 11. Chapter summary

The main ideas in this chapter fit together as follows:

- **AI** is the broad field of building systems that perform tasks associated with intelligence.
- **Rule-based AI** follows instructions written by people.
- **Machine Learning** learns patterns from examples.
- **Supervised learning** learns from labelled examples.
- **Unsupervised learning** finds patterns in unlabelled data.
- **Reinforcement learning** learns from actions and reward feedback.
- **Deep Learning** uses neural networks with multiple layers.
- **Generative AI** creates new content such as text, images, audio, video or code.
- **An LLM** is a large language model, usually a deep-learning model, that processes and generates language.
- **A prompt** is the input given to a model.
- **A token** is a unit of text processed by a language model.
- **A parameter** is a learned numerical value inside a model.
- **Training** is the learning stage; **inference** is using the trained model.

### A useful mental map

AI is the broad umbrella. Machine Learning is one approach within AI, and Deep Learning is one approach within Machine Learning. Generative AI describes systems that create content; many modern generative systems use deep learning. LLMs are generative language models built using deep-learning techniques.

Do not treat this as a perfect set of four nested circles: Generative AI is better understood as a capability that can be implemented with different model families.

---

## 12. Check your understanding

Try to explain these in your own words without looking back at the chapter:

1. What is Artificial Intelligence? Give two examples.
2. How can an AI system work without Machine Learning?
3. How is Machine Learning different from rule-based programming?
4. What is the difference between supervised, unsupervised and reinforcement learning?
5. How are AI, ML and Deep Learning related?
6. What is the difference between a discriminative model and a generative model?
7. What does LLM stand for?
8. What is a token, and why does an LLM use tokens?
9. What is the difference between a pre-trained model and a fine-tuned model?
10. In HireReady, did you train the LLaMA model, or did you use it for inference?

### Before moving to the next chapter

- [ ] Read the chapter and explain the main concepts aloud.
- [ ] Run `spam_demo.py` successfully.
- [ ] Understand why the rule-based and learned approaches can give different results.
- [ ] Write a short explanation of how HireReady uses a pre-trained model.
- [ ] Answer the ten check-your-understanding questions in your own words.

---

## Further reading and references

These resources were used to check definitions and provide paths for further learning:

1. [Google for Developers – Introduction to Machine Learning](https://developers.google.com/machine-learning/intro-to-ml/what-is-ml) — definitions of ML, supervised and unsupervised learning, reinforcement learning and generative AI.
2. [Google for Developers – Machine Learning Glossary](https://developers.google.com/machine-learning/glossary/) — concise explanations of ML terminology.
3. [University of Toronto – Introduction to Machine Learning](https://www.teach.cs.toronto.edu/~csc311notes/intro.html) — the relationship between AI, ML, deep learning and LLMs.
4. [University of Michigan – AI Knowledge Base](https://midas.umich.edu/research/ai-sandbox/ai-knowledge-base/) — introductory definitions of AI, ML, deep learning, generative AI and LLMs.
5. [scikit-learn – Getting Started](https://scikit-learn.org/stable/getting_started.html) — using estimators, fitting models and making predictions.
6. [Microsoft – AI for Beginners](https://microsoft.github.io/AI-For-Beginners/) — a structured beginner curriculum with practical lessons.

---

**End of chapter: AI Foundations**

**Next chapter:** Machine Learning Fundamentals — models, training versus inference, overfitting and model evaluation.
