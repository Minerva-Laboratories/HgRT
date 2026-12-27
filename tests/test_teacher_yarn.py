"""Per-sequence YaRN of hgrt.teacher against transformers' rope_type "yarn" on a tiny random model (CPU)."""
import torch

from hgrt.teacher import HFWeights, Teacher, TeacherOptions

from teacher_util import ids, tiny

N0 = 512


def _hf(x, factor):
    rope = None if factor is None else dict(rope_type="yarn", factor=factor, original_max_position_embeddings=N0)
    m = tiny(rope=rope, n_ctx=N0 if factor is None else int(N0 * factor))
    with torch.no_grad():
        return m.model(input_ids=x[None]).last_hidden_state[0]


def test_schedule():
    o = TeacherOptions()
    assert [o.yarn_factor(t) for t in (4096, 262144, 262145, 524288, 524289, 1 << 20)] == [None, None, 2.0, 2.0, 4.0, 4.0]
    assert TeacherOptions(yarn=None).yarn_factor(1 << 20) is None and TeacherOptions(yarn=3).yarn_factor(8) == 3.0


def test_yarn_matches_hf():
    m = tiny(n_ctx=N0)                                         # native window 512, default RoPE
    xs, xm, xl = ids(400, 1), ids(900, 2), ids(1800, 3)
    opt = dict(kv="exact", glance=None, attn_chunk=256, gdn_chunk=320)
    t = Teacher(HFWeights(m), "cpu", options=TeacherOptions(yarn="auto", yarn_schedule=((N0, None), (2 * N0, 2.0), (None, 4.0)), **opt))
    h, offs = t.hidden([xs, xm, xl])                           # one pack: no YaRN, x2, x4 by length
    for i, (x, f) in enumerate(((xs, None), (xm, 2.0), (xl, 4.0))):
        ref = _hf(x, f)
        err = float((h[offs[i]:offs[i + 1]] - ref).abs().max() / ref.abs().max())
        print(f"T {len(x)} yarn {f}: rel err vs HF {err:.2e}")
        assert err < 2e-4
    plain = _hf(xl, None)                                      # and YaRN does change the long sequence
    assert (h[offs[2]:] - plain).abs().max() > 1e-2 * plain.abs().max()
    h4, _ = Teacher(HFWeights(m), "cpu", options=TeacherOptions(yarn=4, **opt)).hidden([xs])     # fixed factor
    assert (h4 - _hf(xs, 4.0)).abs().max() < 2e-4 * h4.abs().max()
