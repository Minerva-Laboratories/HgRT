"""hgrt.teacher against transformers on a tiny random Qwen3.5-MoE (CPU): the routed-expert block, and the whole
layer-major chunked prefill with the exact read."""
import torch

from hgrt.teacher import HFWeights, Teacher, TeacherOptions
from hgrt.teacher.layers import moe_block

from teacher_util import ids, tiny


def test_moe_block_matches_hf():
    m = tiny()
    src = HFWeights(m)
    x = torch.randn(1000, 64)
    for li in (0, 3):
        W = src.materialize(src.stage(li), "cpu", torch.float32)
        ref = m.model.layers[li].mlp(x[None])[0]
        got = moe_block(x, W, src.cfg["top_k"])
        assert (got - ref).abs().max() <= 1e-5 * ref.abs().max(), (got - ref).abs().max()


def test_exact_prefill_matches_hf():
    m = tiny()
    x = ids(1500)
    with torch.no_grad():
        ref = m.model(input_ids=x[None]).last_hidden_state[0]
    for o in (TeacherOptions(kv="exact", glance=None, attn_chunk=256, gdn_chunk=192, moe_chunk=500, overlap=True),
              TeacherOptions(kv="exact", glance=None, attn_chunk=1024, gdn_chunk=8192, overlap=False)):
        t = Teacher(HFWeights(m), "cpu", options=o)
        h, offs = t.hidden([x[:700], x])                       # a pack of two sequences
        err = (h[offs[1]:] - ref).abs().max() / ref.abs().max()
        err0 = (h[:700] - ref[:700]).abs().max() / ref.abs().max()
        print("exact prefill rel err", float(err), float(err0))
        assert err < 2e-4 and err0 < 2e-4, (err, err0)


def test_pause_and_resume_is_bit_identical():
    m = tiny()
    x = [ids(900), ids(300, 4)]
    o = TeacherOptions(kv="fovea", glance=True, attn_chunk=256)
    ref, _ = Teacher(HFWeights(m), "cpu", options=o).hidden(x)
    t = Teacher(HFWeights(m), "cpu", options=o)
    h, _ = t.hidden(x, stop=lambda li: li == 5)
    assert h is None and t.paused[0] == 5
    state = (t.paused[0], t.paused[1].clone())
    h, _ = Teacher(HFWeights(m), "cpu", options=o).hidden(x, resume=state)
    assert torch.equal(h, ref)
