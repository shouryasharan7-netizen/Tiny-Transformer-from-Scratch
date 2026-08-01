# 🧠 Tiny Transformer from Scratch (PyTorch)

This project implements a character-level, GPT-style Transformer model built entirely from scratch using only PyTorch and NumPy. No pre-trained weights or Hugging Face libraries were used. The model was trained on the TinyShakespeare dataset to predict and generate text character-by-character.

## 🏗️ What is a Transformer?

A Transformer is a deep learning architecture that relies on **self-attention mechanisms** to process sequential data. Unlike older RNNs or LSTMs, Transformers process input data in parallel, making them highly efficient.

### The Core: Self-Attention Math

The secret sauce of the Transformer is self-attention, which allows the model to weigh the importance of different tokens in a sequence, regardless of their distance from one another.

Given an input sequence, the model projects the data into three matrices: **Queries ($Q$)**, **Keys ($K$)**, and **Values ($V$)**. 

The attention scores are calculated using the scaled dot-product attention formula:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

1. **$QK^T$ (Dot Product):** Calculates the "affinity" or relevance between every token and every other token.
2. **$\sqrt{d_k}$ (Scaling):** Divides the scores by the square root of the head size (embedding dimension per head) to keep the variance in check and prevent the softmax gradients from vanishing.
3. **Masking:** In a causal language model (like GPT), a lower-triangular mask is applied before the softmax to prevent tokens from "looking into the future" during training.
4. **Softmax:** Normalizes the scores into probabilities.
5. **$\times V$:** Multiplies the probabilities by the Value matrix to aggregate the final context-aware representations.

## 🛠️ Architecture Choices

This "Tiny" GPT uses a scaled-down architecture tailored for a character-level task on a standard CPU/Mac GPU:

* **Embedding Dimension (`n_embd = 192`):** A smaller embedding dimension was chosen to fit in memory while still providing enough capacity to capture character-level patterns.
* **Layers (`n_layer = 6`) & Heads (`n_head = 6`):** Stacking 6 layers with 6 attention heads allows the model to learn multiple, complex hierarchical representations of the text without suffering from extreme overfitting or excessive training times.
* **Block Size (`block_size = 128`):** The context window. The model looks at a maximum of 128 characters backward to predict the 129th character.

## 🧠 Lessons Learned: Gradient Flow & Residual Connections

One of the most critical parts of building this from scratch was understanding **why** residual (skip) connections are necessary.

Without residual connections, deep networks suffer from the **vanishing gradient problem**. During backpropagation, the gradients are repeatedly multiplied by the derivatives of the activation functions. If these values are small, the gradient shrinks to zero, meaning the earliest layers of the network stop learning. 

Residual connections solve this by adding the original input back to the output of a sub-layer:
$$\text{Output} = \text{LayerNorm}(x + \text{SubLayer}(x))$$

This simple addition creates an "express lane" for the gradient to flow backward unimpeded. Additionally, in Transformers, self-attention aggressively mixes information; residual connections help "remind" the network of the original token representations, ensuring the contextual data stays grounded. 

## 🚀 Training Results

![Training Loss Curve](loss_curve.png)

### Sample Output (Untrained vs. Trained)

**Epoch 1 (Random noise):**
> *aH, u8! kj. 9zP...*

**Epoch 3000 (Learning structure and pseudo-words):**
> *I acons his fiends, another king,
> Why bid have for time with amople about;
> And thou shall purpet as a bless a cityrant.
> The Lost Sun was is day's power?
> What I shall at it it of the foart,
> And on't with the Clausius and to that a chall,
> A bidath, now, can the turns, ever so me my green,
> That have duist before pace or venour: York
> my fap I maidion, though all uf; must Citius Marcy and saque
> To Bishop that with her friends in whin to do intood.*
>
> *First Citizen:
> To happy, I am my more more in of gro*