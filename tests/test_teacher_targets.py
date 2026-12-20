"""Stored teacher targets reproduce the loss of live targets (tiny random model, CPU): the trainer's chunk-wise
reverse KL (Mercurius-Pipeline train/losses.py chunk_terms: log_softmax of h @ W[:V].T per chunk, sum_v p_s (log p_s -
log p_t)) from StoredTeacher.hidden against the live Teacher.hidden; top-k + tail records against the live bucketed
distribution."""
import torch
import torch.nn.functional as F

from hgrt.teacher import HFWeights, Teacher, TeacherOptions
from hgrt.teacher.targets import StoredTeacher, TargetReader, TargetWriter, topk_full, topk_logprobs

from teacher_util import ids, tiny


def reverse_kl(h_s, W_s, t_lp_of, chunk=256):
    """mean over positions of KL(student || teacher), chunk-wise; t_lp_of(a, b) -> teacher log-probs of rows a..b."""
    tot = 0.0
    for a in range(0, h_s.shape[0], chunk):
        s_lp = F.log_softmax((h_s[a:a + chunk] @ W_s.T).float(), -1)
        tot += float((s_lp.exp() * (s_lp - t_lp_of(a, a + chunk))).sum())
    return tot / h_s.shape[0]


def test_stored_targets_reproduce_the_live_loss(tmp_path):
    m = tiny()
    src = HFWeights(m)
    t = Teacher(src, "cpu", options=TeacherOptions(kv="fovea", glance=True, attn_chunk=256))
    xs = [ids(1300, 5), ids(700, 6)]
    live, offs = t.hidden(xs)
    head = src.lm_head("cpu", torch.float32)
    V = head.shape[0]
    g = torch.Generator().manual_seed(0)
    # a student close to the teacher, as in distillation: perturbed teacher states, its own head
    W_s = head + 0.05 * torch.randn(head.shape, generator=g)
    h_s = [live[offs[i]:offs[i + 1]] + 0.3 * torch.randn(len(x), 64, generator=g) for i, x in enumerate(xs)]
    t_lp = lambda h: (lambda a, b: F.log_softmax((h[a:b] @ head.T).float(), -1))
    L_live = [reverse_kl(h_s[i], W_s, t_lp(live[offs[i]:offs[i + 1]])) for i in range(2)]
    tol = {"hidden_fp16": 2e-3, "hidden_int8": 5e-2}
    for kind in ("hidden_fp16", "hidden_int8"):
        d = str(tmp_path / kind)
        w = TargetWriter(d, kind, 64, V=V)
        assert t.write(xs[:1], w)
        w.close()
        w = TargetWriter(d, kind, 64, V=V, resume=True)          # second run: the first sequence is skipped
        assert w.has(xs[0]) and not w.has(xs[1])
        assert t.write(xs[1:], w) and len(w.idx["seqs"]) == 2
        w.close()
        st = StoredTeacher(d, head, device="cpu", dtype=torch.float32)
        for i, x in enumerate(xs):
            hs = st.hidden(x)
            L = reverse_kl(h_s[i], W_s, t_lp(hs))
            herr = float((hs - live[offs[i]:offs[i + 1]]).norm() / live[offs[i]:offs[i + 1]].norm())
            print(f"{kind}: seq {i} reverse KL stored {L:.6f} live {L_live[i]:.6f} (rel diff {abs(L - L_live[i]) / L_live[i]:.2e}), "
                  f"hidden rel err {herr:.2e}")
            assert abs(L - L_live[i]) <= tol[kind] * L_live[i]
        try:
            st.hidden(ids(100, 9))
            assert False
        except KeyError:
            pass
    # top-k + tail
    k, d = 16, str(tmp_path / "topk")
    w = TargetWriter(d, "topk", k, V=V)
    assert t.write(xs, w)
    w.close()
    r = TargetReader(d)
    for i in range(2):
        hl = live[offs[i]:offs[i + 1]]
        stored = lambda a, b: topk_full(*r.topk(i, a, b), V)
        bucket = lambda a, b: topk_full(*topk_logprobs(hl[a:b], head, k), V)
        Ls, Lb = reverse_kl(h_s[i], W_s, stored), reverse_kl(h_s[i], W_s, bucket)
        print(f"topk {k}: seq {i} reverse KL stored {Ls:.6f}, live bucketed {Lb:.6f} (rel diff {abs(Ls - Lb) / Lb:.2e}), "
              f"live full {L_live[i]:.6f}")
        assert abs(Ls - Lb) <= 2e-3 * Lb
        ids_, lp, tail = r.topk(i)
        assert torch.allclose(lp.exp().sum(-1) + tail.exp(), torch.ones(len(lp)), atol=2e-3)
