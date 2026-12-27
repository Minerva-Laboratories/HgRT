"""MoE expert streaming: experts read from a GGUF on NVMe, cached in host memory and VRAM, prefetched
from the next layer's router, misses computed on the CPU. See the README, "Qwen3.5 / 3.6 MoE engine"."""
