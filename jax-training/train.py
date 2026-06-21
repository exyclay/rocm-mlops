#!/usr/bin/env python3
"""JAX/Flax training on AMD ROCm GPUs."""
import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import train_state
import optuna
import time

print(f"JAX devices: {jax.devices()}")
print(f"Backend: {jax.default_backend()}")

class TransformerBlock(nn.Module):
    embed_dim: int = 768
    num_heads: int = 12
    
    @nn.compact
    def __call__(self, x):
        attn = nn.MultiHeadDotProductAttention(num_heads=self.num_heads)(x, x)
        x = nn.LayerNorm()(x + attn)
        ff = nn.Dense(self.embed_dim * 4)(x)
        ff = nn.gelu(ff)
        ff = nn.Dense(self.embed_dim)(ff)
        return nn.LayerNorm()(x + ff)

def create_train_state(rng, model, learning_rate, input_shape):
    params = model.init(rng, jnp.ones(input_shape))['params']
    return train_state.TrainState.create(
        apply_fn=model.apply, params=params, tx=optuna.adam(learning_rate)
    )

@jax.jit
def train_step(state, batch):
    def loss_fn(params):
        logits = state.apply_fn({'params': params}, batch['input_ids'])
        loss = jnp.mean((logits - batch['labels'])**2)
        return loss
    grads = jax.grad(loss_fn)(state.params)
    return state.apply_gradients(grads=grads)

if __name__ == "__main__":
    model = TransformerBlock()
    rng = jax.random.PRNGKey(0)
    state = create_train_state(rng, model, 1e-4, (1, 512, 768))
    print(f"Parameters: {sum(p.size for p in jax.tree_util.tree_leaves(state.params)):,}")
    print("Training loop started...")
    for step in range(100):
        batch = {"input_ids": jax.random.normal(rng, (1, 512, 768)), "labels": jax.random.normal(rng, (1, 512, 768))}
        state = train_step(state, batch)
        if step % 10 == 0:
            print(f"Step {step}: training...")
    print("Done!")
