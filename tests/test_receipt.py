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
