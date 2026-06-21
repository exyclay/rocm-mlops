#!/usr/bin/env python3
"""DeepSpeed ZeRO training for AMD ROCm."""
import deepspeed
import torch
from torch import nn

class SimpleModel(nn.Module):
    def __init__(self, hidden=4096, layers=24):
        super().__init__()
        self.net = nn.Sequential(*[nn.Linear(hidden, hidden) for _ in range(layers)])
    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    model = SimpleModel()
    engine, optimizer, _, _ = deepspeed.initialize(
        model=model, config="ds_config.json"
    )
    for step in range(1000):
        x = torch.randn(32, 4096).cuda()
        loss = engine(x).mean()
        engine.backward(loss)
        engine.step()
        if step % 100 == 0:
            print(f"Step {step}: loss={loss.item():.4f}")
