# AMD Triton Operators

Custom Triton operators optimized for AMD GPUs.

## Operators
- Fused LayerNorm
- RMSNorm
- SwiGLU activation
- Rotary Embedding

## Usage
```python
from ops import fused_layernorm, rmsnorm
x = torch.randn(2, 512, 768).cuda()
y = fused_layernorm(x)
```