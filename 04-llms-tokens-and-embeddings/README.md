# Chapter 04: LLMs, Tokens and Embeddings

## 1. What is a Large Language Model (LLM)?

A **Large Language Model (LLM)** is a type of deep learning model trained on large amounts of text data to understand and generate human-like language.

LLMs learn patterns, relationships and structures in language during training. They can perform tasks such as answering questions, summarising text, translating languages, writing code and generating content.

Most modern generative LLMs work by predicting the next token based on the tokens that came before it.

**Examples of LLMs:**
- GPT – OpenAI
- Gemini – Google
- Claude – Anthropic
- Llama – Meta
- Mistral – Mistral AI

⭐ **Important:** GPT is a family of AI models, whereas ChatGPT is an application that allows users to interact with AI models.

## 2. Tokens and Tokenisation

A **token** is a small unit of text that an LLM processes. A token can represent a complete word, part of a word, a number or punctuation.

For example, the sentence:

`I love machine learning.`

may be divided into tokens such as:

- I
- love
- machine
- learning
- .

The exact tokenisation depends on the tokenizer used by the model.

**Tokenisation** is the process of breaking input text into smaller units called tokens. These tokens are then converted into numerical IDs that the model can process.

Why do LLMs use tokens instead of directly processing words?

- Text needs to be converted into numerical representations for a neural network.
- Subword tokenisation helps handle unfamiliar words.
- It allows models to process different languages, numbers and punctuation.
- It provides a manageable vocabulary instead of requiring a separate entry for every possible word.

⭐ **Important:** One token is not necessarily equal to one word. A word can be represented by multiple tokens, and some tokens can contain spaces or punctuation.

## 3. Vocabulary

A **vocabulary** is the collection of all tokens that a tokenizer knows about.

Each token is assigned a unique numerical ID. When text is tokenised, the tokenizer converts the tokens into these IDs.

For example:

| Token | Token ID |
|---|---:|
| I | 10 |
| love | 25 |
| AI | 48 |

*These IDs are only illustrative.*

The model uses these numerical IDs to look up the corresponding learned representations.

## 4. Embeddings

⭐ **Important**

An **embedding** is a numerical vector representation of a token, word, sentence or other piece of information.

Machine learning models cannot directly understand the meaning of text. Embeddings convert text into numerical vectors that models can work with.

For example, words such as `king`, `queen`, `man` and `woman` can have vector representations that capture relationships between their meanings.

Embeddings are useful because they allow systems to compare text based on meaning rather than only matching exact words.

**Common applications:**
- Semantic search
- Recommendation systems
- Document retrieval
- Chatbots
- Retrieval-Augmented Generation (RAG)

### Token ID vs Embedding

These two concepts are related but different.

- **Token ID:** A numerical identifier assigned to a token by the tokenizer.
- **Embedding:** A vector of numbers representing that token in a learned numerical space.

A token ID identifies a token, while its embedding provides a representation that the model can use.

## 5. Embedding Vectors and Semantic Similarity

An embedding vector is a list of numerical values representing information about a token or piece of text.

For example:

`"I love programming"`

and

`"I enjoy coding"`

use different words, but their meanings are similar.

An embedding model may represent these sentences as vectors that are close to each other in the embedding space.

This is called **semantic similarity**.

Semantic similarity measures how closely two pieces of text are related in meaning.

It is particularly useful in search systems where a user may search using different words from those present in a document.

## 6. Cosine Similarity

⭐ **Important**

**Cosine similarity** is a measure used to calculate how similar two vectors are by comparing the angle between them.

It is commonly used with text embeddings to measure semantic similarity.

The formula is:

\[
\text{Cosine Similarity} =
\frac{A \cdot B}{||A|| \times ||B||}
\]

Where:
- A and B are two vectors.
- A · B represents their dot product.
- ||A|| and ||B|| represent their magnitudes.

The result generally ranges from -1 to +1.

- **+1:** Vectors point in the same direction.
- **0:** Vectors are perpendicular.
- **-1:** Vectors point in opposite directions.

In many text-embedding applications, a higher cosine similarity indicates that two pieces of text are more semantically similar.

**Example:**

If a user searches for "How to learn Python?" and a document contains "A beginner's guide to Python programming", an embedding-based search system can identify the document as relevant even though the wording is different.

## 7. Word Embeddings vs Sentence Embeddings

Both represent text as numerical vectors, but they operate at different levels.

**Word embeddings:**
- Represent individual words as vectors.
- Capture relationships between words.
- Useful in language-processing tasks.

**Sentence embeddings:**
- Represent an entire sentence or text passage as a single vector.
- Capture the overall meaning of the text.
- Useful in semantic search, document comparison and retrieval systems.

For example, a sentence embedding model can compare two complete sentences and estimate whether they convey similar meanings.

## 8. Static vs Contextual Embeddings

⭐ **Important**

### Static Embeddings

Static embeddings assign the same vector to a word regardless of the context in which it appears.

For example, the word "bank" would have the same embedding in:

- "I deposited money in the bank."
- "We sat near the river bank."

This makes it difficult to represent words with multiple meanings accurately.

Examples: Word2Vec and GloVe.

### Contextual Embeddings

Contextual embeddings generate representations based on the surrounding words and context.

In the previous examples, the word "bank" can receive different representations depending on whether the sentence discusses money or a river.

Modern Transformer-based models use contextual representations.

Examples: BERT and GPT-based models.

**Main difference:** Static embeddings represent a word independently, whereas contextual embeddings represent it based on how it is used in a sentence.

## 9. Context Window

⭐ **Important**

A **context window** is the maximum amount of text, measured in tokens, that an LLM can process at one time.

It determines how much information the model can consider while generating a response.

The context window can include:
- System instructions
- User messages
- Previous conversation
- Documents or other information provided to the model

For example, if a model has a context window of 32,000 tokens, it can process up to that many tokens in its context, subject to the model's specific limits.

A larger context window allows a model to work with longer conversations and documents.

However, a larger context window does not automatically mean that the model will understand every detail perfectly.

## 10. Training Data vs Context

These concepts are often confused.

**Training data:**
- Used during the model's training process.
- Helps the model learn patterns by adjusting its parameters.
- Forms part of what the model has learned.

**Context:**
- Information supplied to the model when it is being used.
- Helps the model generate a response relevant to the current task.
- Does not automatically update the model's parameters.

For example, if we provide a PDF to an LLM and ask it to summarise the document, the PDF becomes part of the model's context. It does not mean the model has been retrained on that PDF.

---

# Interview Questions and Answers

## 1. ⭐ What is an LLM, and how does it work?

A Large Language Model is a deep learning model trained on large amounts of text data to understand and generate human-like language.

During training, the model learns patterns, relationships and structures in language. Most modern generative LLMs use a next-token prediction approach. This means that given some input text, the model predicts what token is most likely to come next.

For example, if the input is "The capital of India is", the model may predict "New" followed by "Delhi".

This prediction process happens repeatedly until the model generates a complete response.

LLMs can perform many tasks, including answering questions, summarising documents, translating languages and generating code. Examples include GPT, Gemini, Claude and Llama.

## 2. ⭐ What are tokens, and why do LLMs use them?

Tokens are the basic units of text that an LLM processes. A token can be a complete word, part of a word, punctuation or another text unit.

LLMs use tokens because neural networks work with numerical data rather than raw text. A tokenizer first divides the input into tokens and converts them into numerical IDs.

These IDs are then used to obtain numerical representations called embeddings.

Tokenisation also helps models handle unfamiliar words. Instead of requiring every possible word to exist as a separate vocabulary entry, a tokenizer can break words into smaller subword units.

It is also important to understand that tokens and words are not the same. One word may contain multiple tokens, depending on the tokenizer.

## 3. ⭐ What is a tokenizer, and how does it work?

A tokenizer is a component that converts text into tokens that a language model can process.

It first breaks the input text into smaller units according to its tokenisation rules. These units are then mapped to numerical IDs from the tokenizer's vocabulary.

For example, a sentence such as "I love AI" is split into tokens, and each token is assigned an ID.

The model uses these IDs to access their learned representations and process the input.

Tokenizers are important because they determine how text is represented before it enters the model. Different models can use different tokenizers, so the same sentence may produce different token counts across models.

## 4. ⭐ What are embeddings in machine learning?

Embeddings are numerical vector representations of data, such as words, sentences, images or other information.

In natural language processing, embeddings help convert text into a format that machine learning models can work with.

The important part is that embeddings can capture relationships between meanings. For example, sentences with similar meanings may have vectors that are close to each other in the embedding space.

This makes embeddings useful in applications such as semantic search, recommendation systems, chatbots and RAG.

Instead of relying only on exact keyword matching, a system can use embeddings to find information based on meaning.

## 5. What is the difference between tokenisation and embeddings?

Tokenisation and embeddings are two different stages of text processing.

Tokenisation breaks text into smaller units called tokens and maps them to numerical IDs.

Embeddings convert those token IDs into numerical vectors that represent the tokens in a learned space.

For example, when we provide a sentence to an LLM, the tokenizer first converts it into token IDs. The model then uses its embedding layer to obtain vector representations.

So, tokenisation identifies and encodes the text, while embeddings provide numerical representations that the model can use for further processing.

## 6. ⭐ What is semantic similarity?

Semantic similarity measures how close two pieces of text are in meaning, even when they use different words.

For example, "How can I learn Python?" and "Best way to start programming in Python" use different wording but express similar ideas.

An embedding model converts both sentences into vectors. A similarity measure can then compare these vectors to estimate how closely their meanings are related.

Semantic similarity is useful in search engines, chatbots, document retrieval and recommendation systems.

It helps systems retrieve relevant information based on meaning rather than depending only on exact keyword matches.

## 7. ⭐ What is cosine similarity, and why is it used with embeddings?

Cosine similarity measures the similarity between two vectors by calculating the cosine of the angle between them.

It is commonly used with embeddings because it helps determine whether two pieces of text have similar meanings.

For example, if a user searches for "best programming language for beginners", a document containing "Python is a good first language for new programmers" may be considered relevant.

The embedding model converts both texts into vectors, and cosine similarity compares those vectors.

A higher score generally indicates greater similarity in common text-embedding applications.

It is widely used in semantic search, recommendation systems and RAG applications.

## 8. What is the difference between word embeddings and sentence embeddings?

Word embeddings represent individual words as numerical vectors, while sentence embeddings represent an entire sentence or passage as a single vector.

Word embeddings are useful for understanding relationships between individual words.

Sentence embeddings capture the overall meaning of a complete sentence, making them useful for tasks such as semantic search, document retrieval and comparing two sentences.

For example, if we want to compare two complete questions to determine whether they are asking the same thing, sentence embeddings are generally more suitable.

## 9. ⭐ What is the difference between static and contextual embeddings?

Static embeddings assign the same vector to a word regardless of how it is used in a sentence.

For example, the word "bank" receives the same representation in both financial and river-related contexts.

Contextual embeddings generate representations based on the surrounding words. This means the word "bank" can have different representations depending on its meaning in the sentence.

Word2Vec and GloVe are examples of static embedding approaches, while Transformer-based models such as BERT produce contextual representations.

Contextual embeddings are more effective at handling words with multiple meanings because they consider the surrounding context.

## 10. ⭐ What is a context window in an LLM?

A context window is the maximum number of tokens that an LLM can process at one time.

It determines how much information the model can consider while generating a response.

For example, if we are using an LLM to summarise a long document, the document needs to fit within the model's available context window, along with the instructions and other conversation content.

A larger context window allows the model to process longer documents and conversations.

However, a larger context window does not guarantee that the model will remember or use every detail perfectly.

## 11. Does an LLM actually understand language like a human?

An LLM can process language, identify patterns and generate responses that often appear very human-like.

However, it does not understand language in exactly the same way a human does.

It learns statistical patterns and relationships from training data and uses those patterns to generate responses.

For example, it can explain a programming concept, write code or answer questions because it has learned patterns related to those tasks.

However, it does not have human experiences or awareness. It can also generate incorrect information while sounding confident.

Therefore, an LLM can demonstrate impressive language abilities, but its capabilities should not be confused with human understanding.

## 12. What is the difference between an LLM and an embedding model?

An LLM is primarily designed to process and generate language. It can answer questions, summarise text, generate content and perform other language-related tasks.

An embedding model converts text into numerical vectors that capture semantic information.

For example, an LLM can generate an answer to a question, while an embedding model can convert that question into a vector and help find documents with similar meanings.

Both are useful in modern AI applications. In a RAG system, an embedding model helps retrieve relevant documents, and an LLM uses the retrieved information to generate an answer.

---

# Quick Revision

| Concept | Meaning |
|---|---|
| LLM | Deep learning model trained on large amounts of text |
| Token | Small unit of text processed by an LLM |
| Tokenisation | Breaking text into tokens |
| Vocabulary | Collection of tokens known to a tokenizer |
| Token ID | Numerical identifier assigned to a token |
| Embedding | Numerical vector representation of information |
| Semantic similarity | Similarity between meanings |
| Cosine similarity | Measures similarity between vector directions |
| Word embedding | Vector representation of an individual word |
| Sentence embedding | Vector representation of a complete sentence |
| Static embedding | Same representation regardless of context |
| Contextual embedding | Representation depends on surrounding context |
| Context window | Maximum number of tokens processed at one time |

## Speaking Practice

Try answering these questions without looking at the notes:

1. Explain how an LLM processes a user's input.
2. What happens when text is converted into tokens?
3. Explain the difference between a token ID and an embedding.
4. How do embeddings help in semantic search?
5. Explain cosine similarity with an example.
6. What is the difference between static and contextual embeddings?
7. What is a context window, and why does it matter?
8. What is the difference between an LLM and an embedding model?

## Further Learning

- [Hugging Face – NLP Course](https://huggingface.co/learn/nlp-course)
- [OpenAI – Tokenizer](https://platform.openai.com/tokenizer)
- [Google – Embeddings](https://developers.google.com/machine-learning/crash-course/embeddings)
- [Sentence Transformers Documentation](https://www.sbert.net/)