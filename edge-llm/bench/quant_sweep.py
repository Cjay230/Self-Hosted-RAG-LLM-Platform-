"""E7: quantization sweep. 7B and 3B at 4, 8 and 16-bit; full GPU, partial offload and CPU only.
Logs VRAM, latency, tokens/s, watts and joules per answer (watts x seconds)."""
import subprocess, threading, time                                 # nvidia-smi calls, power sampling thread, timing
import numpy as np                                                 # averages
from src.llm import generate                                       # Ollama client

TAGS = {('7b', 4): 'qwen2.5:7b-instruct-q4_K_M', ('7b', 8): 'qwen2.5:7b-instruct-q8_0', ('7b', 16): 'qwen2.5:7b-instruct-fp16',
        ('3b', 4): 'qwen2.5:3b-instruct-q4_K_M', ('3b', 8): 'qwen2.5:3b-instruct-q8_0', ('3b', 16): 'qwen2.5:3b-instruct-fp16'}  # Ollama tags per size and bit width
PLACEMENT = {'full GPU': {}, 'partial offload': {'num_gpu': 14}, 'CPU only': {'num_gpu': 0}}  # num_gpu = layers kept on the GPU


def gpu_query(field):
    """Read one nvidia-smi field (e.g. memory.used in MiB, power.draw in W); None without an NVIDIA GPU."""
    try:
        out = subprocess.run(['nvidia-smi', f'--query-gpu={field}', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5).stdout  # one number per GPU
        return float(out.strip().split('\n')[0])                   # first GPU
    except Exception:
        return None                                                # no GPU or no driver


class PowerMeter:
    """Samples GPU power every 0.2 s in the background while an answer is generated."""

    def __enter__(self):
        self.samples, self.on = [], True                           # watt readings, sampling flag
        def loop():
            while self.on:                                         # until the answer finishes
                w = gpu_query('power.draw')                        # current board power in watts
                if w is not None: self.samples.append(w)           # keep it
                time.sleep(0.2)                                    # 5 samples per second
        self.t = threading.Thread(target=loop, daemon=True); self.t.start()  # start sampling
        return self

    def __exit__(self, *a):
        self.on = False; self.t.join()                             # stop sampling
        self.watts = float(np.mean(self.samples)) if self.samples else None  # mean power during the answer


def run_one(tag, options, prompts):
    """Average latency, tokens/s, peak VRAM, watts and joules per answer over the prompts."""
    rows = []                                                      # per-prompt measurements
    for p in prompts:                                              # e.g. the 20 benchmark questions
        with PowerMeter() as pm:                                   # measure power during generation
            out = generate(p, tag, options=options)                # one answer
        vram = gpu_query('memory.used')                            # memory in use after loading (MiB)
        joules = pm.watts * out['latency_s'] if pm.watts else None # energy = watts x seconds
        rows.append((out['latency_s'], out['tokens_per_s'], out['output_tokens'], vram, pm.watts, joules))
    a = np.array(rows, dtype=float)                                # table of numbers (None becomes nan)
    keys = ['latency_s', 'tokens_per_s', 'output_tokens', 'vram_mib', 'watts', 'joules_per_answer']
    return {k: float(np.nanmean(a[:, i])) for i, k in enumerate(keys)}, a  # means and the raw rows (for the latency regression)
