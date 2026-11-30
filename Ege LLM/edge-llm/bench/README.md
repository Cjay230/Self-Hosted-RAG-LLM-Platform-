# bench — speed test

---

## quant_sweep.py — speed and memory of different model sizes

**What it's for:** running the 3B and 7B models in different sizes and setups and recording speed, memory and power. Needs an NVIDIA GPU, e.g. on Colab.

**The setups it tries (real lines):**
```python
TAGS = {('7b', 4): 'qwen2.5:7b-instruct-q4_K_M', ('7b', 8): 'qwen2.5:7b-instruct-q8_0', ('7b', 16): 'qwen2.5:7b-instruct-fp16',
PLACEMENT = {'full GPU': {}, 'partial offload': {'num_gpu': 14}, 'CPU only': {'num_gpu': 0}}  # num_gpu = layers kept on the GPU
```

**What those mean:**
- `q4_K_M`, `q8_0`, `fp16`: the model squeezed to 4, 8 or 16 bits per number. Smaller is faster but can be less accurate.
- `full GPU`, `partial offload`, `CPU only`: how much of the model sits on the graphics card.

**Example:** on the laptop (no NVIDIA GPU) these rows say "not applicable" in `results/quantization.csv`. Carla measured CPU speed with `eval/run_local.py quant` instead: about 23 seconds per answer for the 3B model.
