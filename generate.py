import torch
from data import get_shakespeare
from model import GPT

device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')

text = get_shakespeare()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
decode = lambda l: ''.join([itos[i] for i in l])

model = GPT(
    vocab_size=vocab_size,
    n_embd=192,
    block_size=128,
    n_head=6,
    n_layer=6,
    dropout=0.2
).to(device)

model.load_state_dict(torch.load('model.pt', map_location=device))
model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)[0].tolist()

print("\n--- GENERATED TEXT ---\n")
print(decode(generated))