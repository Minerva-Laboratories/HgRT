"""Generation with the shared quantized model adapter and CUDA graph decoder."""
import torch

from .generic.adapters import Runner
from .generic.config import DEV
from .generic.decode import generate, stop_ids


class Pipeline:
    def __init__(self, model, prefill_chunk=2048):
        if prefill_chunk < 1:
            raise ValueError("prefill_chunk must be positive")
        self.R = Runner(model)
        self.prefill_chunk = prefill_chunk

    @torch.no_grad()
    def prefill(self, ids, *, extra=1024):
        if not len(ids):
            raise ValueError("The prompt must contain at least one token")
        return self.R.prefill(ids, chunk=self.prefill_chunk, extra=extra)

    @torch.no_grad()
    def generate(self, prompt, max_new=64, decode="glance20"):
        if max_new < 0:
            raise ValueError("max_new must be nonnegative")
        ids = torch.tensor(self.R.tok(prompt)["input_ids"], device=DEV)
        snap = self.prefill(ids, extra=max_new + 8)
        tokens = generate(self.R, decode, snap, max_new=max_new, stops=stop_ids(self.R), graph=True,
                          consume_snapshot=True)
        return self.R.tok.decode(tokens)
