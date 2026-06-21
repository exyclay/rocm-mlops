#!/usr/bin/env python3
"""Megatron-LM pretraining for AMD GPUs."""
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import os

def setup_distributed():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    return local_rank

class GPTModel(torch.nn.Module):
    def __init__(self, vocab_size=50304, hidden_size=4096, num_layers=32, num_heads=32):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.layers = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(hidden_size, num_heads, hidden_size*4, batch_first=True)
            for _ in range(num_layers)
        ])
        self.ln_f = torch.nn.LayerNorm(hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    
    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(self.ln_f(x))

if __name__ == "__main__":
    local_rank = setup_distributed()
    model = GPTModel().cuda()
    model = DDP(model, device_ids=[local_rank])
    print(f"Rank {local_rank}: Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(1000):
        inp = torch.randint(0, 50304, (2, 1024)).cuda()
        out = model(inp)
        loss = torch.nn.functional.cross_entropy(out.view(-1, 50304), inp.view(-1))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step % 100 == 0:
            print(f"Step {step}: loss={loss.item():.4f}")
