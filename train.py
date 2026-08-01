import torch
import matplotlib.pyplot as plt
from data import get_shakespeare
from model import GPT

# Hyperparameters
batch_size = 32
block_size = 128
max_iters = 3000
eval_interval = 300
learning_rate = 3e-4
device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
n_embd = 192
n_head = 6
n_layer = 6
dropout = 0.2

print(f"Using device: {device}")

# Dataset Preparation
text = get_shakespeare()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i+block_size] for i in ix])
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(200)
        for k in range(200):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# Initialize Model & Optimizer
model = GPT(vocab_size, n_embd, block_size, n_head, n_layer, dropout).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

train_losses, val_losses, steps = [], [], []

for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss(model)
        print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        steps.append(iter)
        train_losses.append(losses['train'])
        val_losses.append(losses['val'])

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Save checkpoint
torch.save(model.state_dict(), 'model.pt')
print("Model checkpoint saved to model.pt")

# Plot Loss Curves
plt.figure(figsize=(10, 6))
plt.plot(steps, train_losses, label='Train Loss', color='blue')
plt.plot(steps, val_losses, label='Validation Loss', color='orange')
plt.xlabel('Steps')
plt.ylabel('Cross-Entropy Loss')
plt.title('Tiny Transformer Training & Validation Loss')
plt.legend()
plt.grid(True)
plt.savefig('loss_curve.png')
print("Loss curve saved to loss_curve.png")