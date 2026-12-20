"""Teacher prefill: Qwen3.5 / 3.6 MoE hybrids (Gated DeltaNet + gated GQA attention + routed experts) run layer-major
over a pack of sequences, up to 1M tokens, with exact or FoveaKV 2+2+2 KV storage, Glance page selection in compute
mode, per-sequence YaRN, and a streaming target writer. Design: docs/teacher_prefill.md."""
from .engine import Teacher, TeacherOptions          # noqa: F401
from .weights import HFWeights, LayerFeeder          # noqa: F401
