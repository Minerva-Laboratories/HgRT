"""Optional calibration shared by the dense and incremental native readers."""
import os
from pathlib import Path

import torch
from sparsepage import SparsePageCache

from .reader_tuning import tune_reader


class TunedPages(SparsePageCache):
    """Use the first real sparse query to select a reader for this cache."""

    reader_layout = None

    def attend(self, q):
        if (self.reader_layout is None and self.use_kernel and self.mode == "compute"
                and q.is_cuda and not self._reads_all() and self.n_open()):
            with torch.cuda.device(q.device):
                if not torch.cuda.is_current_stream_capturing():
                    directory = os.environ.get("HGRT_READER_PROFILES")
                    profile = None
                    if directory:
                        group = q.size(0) // self.Hkv
                        name = f"reader-{self.Hkv}-{group}-{self.D}-{self.n}-{self.n_open()}.json"
                        profile = Path(directory).expanduser() / name
                    self.reader_layout, _ = tune_reader(self, q, profile=profile)
        return super().attend(q)
