import torch, tiktoken
from transformers import GPT2LMHeadModel
from models.nanogpt import GPT

enc = tiktoken.get_encoding('gpt2')
idx = torch.tensor([enc.encode("The Eiffel Tower is in the city of")])

my_gpt = GPT.from_pretrained().eval()
hf = GPT2LMHeadModel.from_pretrained('gpt2').eval()

with torch.no_grad():
    a, _, _ = my_gpt(idx)
    b = hf(idx).logits[:, -1:, :]

print("max diff:", (a - b).abs().max().item())
print("allclose:", torch.allclose(a, b, atol=1e-4))
print("next token:", repr(enc.decode([a[0, -1].argmax().item()])))
