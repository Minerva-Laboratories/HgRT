"""Run receipts (CPU only): fields come from the record, missing ones are left off, the SVG is well formed."""
import xml.etree.ElementTree as ET

from hgrt.receipt import Receipt, code128

REC = {"arm": "glance-memory", "L": 524288, "prompt_tokens": 524142, "prefill_s": 3442.8, "ms_per_token": 108.72,
       "decode_peak_MiB": 4056.5, "pinned_host_MiB": 1768.3, "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
       "when": "2026-12-20T08:51:56", "out_sha1": "66e399115ea0d8a5085957402a95ce08bb39a722"}


def test_fields():
    r = Receipt.from_record(REC, model="Mercurius-0.5-4B")
    assert (r.tokens, r.read, r.gpu_short(), len(r.run_id)) == (524142, "Glance + FoveaKV", "RTX 4050 Laptop", 6)
    assert r.barcode_text() == f"HgRT {r.run_id} $0.00"
    assert dict(r.lines()) == {"Prefill": "57m 23s", "Decode": "108.7 ms/tok", "GPU memory, peak": "3.96 GiB",
                               "System RAM, pinned": "1.73 GiB"}


def test_text_punchline_and_width():
    t = Receipt.from_record(REC).text(color=False)
    assert "TOTAL CLOUD BILL" in t and "$0.00" in t and "Tokens sent to the cloud" in t and "YOUR TOKENS AT HOME" in t
    assert max(len(l) for l in t.splitlines()) <= 40


def test_missing_fields_are_left_off():
    r = Receipt.from_record({"L": 1000})
    assert r.lines() == [] and "Machine" not in r.text(color=False) and "Prefill" not in r.text(color=False)


def test_svg_well_formed():
    for rec, total in ((REC, None), (REC, 6141.0), ({"L": 1000}, None)):
        root = ET.fromstring(Receipt.from_record(rec, gpu_total_MiB=total).svg())
        assert root.tag.endswith("svg")


def test_code128_matches_reference():
    # module widths for "HgRT $0.00", checked against python-barcode and decoded with zxing-cpp
    assert "".join(map(str, code128("HgRT $0.00"))) == (
        "2112142311131221142311312133112122221213221231221222311231221231221112242331112")
    assert sum(code128("HgRT $0.00")) == (10 + 3) * 11 + 2


def test_receipt_numbers_differ_between_runs():
    a = Receipt.from_record(REC).run_id
    b = Receipt.from_record({**REC, "arm": "fovea"}).run_id
    assert a != b


# ---- run log (opt-in records) ------------------------------------------------------------------------------------
import json
import os
import types

import pytest

from hgrt import runlog


class _FakeCuda:
    def __init__(self):
        self.peak = 0

    def synchronize(self):
        pass

    def reset_peak_memory_stats(self):
        self.peak = 0

    def max_memory_allocated(self):
        return self.peak

    def current_device(self):
        return 0

    def get_device_properties(self, i):
        return types.SimpleNamespace(name="Test GPU", total_memory=6144 * 2 ** 20)


class _FakeEngine:
    kv, glance, ckpt_path = "foveakv", {"mode": "memory"}, "/x/models--Minerva-Laboratories--Mercurius-0.5-4B-Preview/snapshots/ab"
    layers = []

    def __init__(self, cuda):
        self.cuda = cuda

    def prefill(self, prompt):
        self.cuda.peak = 4600 * 2 ** 20


def test_runlog_record_numbers_only(tmp_path, monkeypatch):
    cuda = _FakeCuda()
    monkeypatch.setitem(__import__("sys").modules, "torch", types.SimpleNamespace(cuda=cuda))
    e = _FakeEngine(cuda)
    rec = runlog.Recorder(e)
    e.prefill([1, 2, 3])
    cuda.peak = 4000 * 2 ** 20
    out = rec.finish(3, 10)
    assert "prefill" not in vars(e)                              # the method is restored
    assert out["model"] == "Mercurius-0.5-4B-Preview" and out["arm"] == "glance-memory"
    assert (out["prompt_tokens"], out["new_tokens"], out["decode_peak_MiB"], out["prefill_peak_MiB"]) == (3, 10, 4000, 4600)
    assert out["gpu_total_MiB"] == 6144 and set(out) <= {
        "source", "when", "model", "arm", "kv", "prompt_tokens", "new_tokens", "prefill_s", "ms_per_token",
        "decode_peak_MiB", "prefill_peak_MiB", "pinned_host_MiB", "gpu", "gpu_total_MiB"}   # no text, no hashes
    f = runlog.append(out, str(tmp_path / "runs.jsonl"))
    r = Receipt.from_record(json.loads(open(f).read().splitlines()[-1]))
    assert r.read == "Glance + FoveaKV" and r.gpu_total_MiB == 6144 and "$0.00" in r.text(color=False)


def test_runlog_off_by_default(monkeypatch):
    monkeypatch.delenv("HGRT_RECORD", raising=False)
    e = types.SimpleNamespace()
    assert not runlog.enabled(e)
    monkeypatch.setenv("HGRT_RECORD", "1")
    assert runlog.enabled(e) and not runlog.enabled(types.SimpleNamespace(record=False))


@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get("HGRT_MERCURIUS05"), reason="set HGRT_MERCURIUS05 to a mercurius-packed-v1 dir")
def test_generate_records_and_same_tokens(tmp_path, monkeypatch):
    from hgrt.mercurius_packed import PackedMercuriusEngine
    e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=512)
    prompt = list(range(100, 164))
    monkeypatch.delenv("HGRT_RECORD", raising=False)
    ref, _ = e.generate(prompt, 32, k=0)
    log = tmp_path / "runs.jsonl"
    monkeypatch.setenv("HGRT_RECORD", "1")
    monkeypatch.setenv("HGRT_RUNLOG", str(log))
    got, _ = e.generate(prompt, 32, k=0)
    assert got == ref and "prefill" not in vars(e)
    rec = json.loads(log.read_text().splitlines()[-1])
    assert rec["prompt_tokens"] == 64 and rec["new_tokens"] == 32 and rec["ms_per_token"] > 0 and rec["prefill_s"] > 0
    assert 0 < rec["decode_peak_MiB"] <= rec["gpu_total_MiB"]
