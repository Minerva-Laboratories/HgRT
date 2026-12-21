"""Run receipts: one long-context run, printed like a till receipt.

    HGRT_RECORD=1 python my_script.py                    # PackedMercuriusEngine.generate appends local run records
    python -m hgrt receipt                               # the last one, from the local run log
    python -m hgrt receipt results.jsonl                 # or any records file (long_eval output)
    python -m hgrt receipt results.jsonl --index 3 --svg run.svg [--png run.png]

A record is one JSON object per line, as experiments/mercurius05/long_eval.py writes them. The fields used are
prompt_tokens (or L), prefill_s, ms_per_token, decode_peak_MiB, pinned_host_MiB, gpu, arm, when and out_sha1;
model and gpu_total_MiB are used when present. Missing fields are left off the receipt, never estimated.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from html import escape
from importlib import resources

READS = {"glance-memory": "Glance + FoveaKV", "glance-compute": "Glance + FoveaKV", "fovea": "FoveaKV",
         "exact": "exact attention", "glance_exact": "Glance, exact KV"}


# Code 128 bar/space widths for symbol values 0..105 (ISO/IEC 15417); 104 = start B, 106 (stop) is 2331112.
_C128 = ("212222 222122 222221 121223 121322 131222 122213 122312 132212 221213 221312 231212 112232 122132 122231 113222 "
         "123122 123221 223211 221132 221231 213212 223112 312131 311222 321122 321221 312212 322112 322211 212123 212321 "
         "232121 111323 131123 131321 112313 132113 132311 211313 231113 231311 112133 112331 132131 113123 113321 133121 "
         "313121 211331 231131 213113 213311 213131 311123 311321 331121 312113 312311 332111 314111 221411 431111 111224 "
         "111422 121124 121421 141122 141221 112214 112412 122114 122411 142112 142211 241211 221114 413111 241112 134111 "
         "111242 121142 121241 114212 124112 124211 411212 421112 421211 212141 214121 412121 111143 111341 131141 114113 "
         "114311 411113 411311 113141 114131 311141 411131 211412 211214 211232").split()


def code128(text: str) -> list[int]:
    """Module widths (bar, space, bar, ...) of a Code 128 set-B symbol for printable ASCII text."""
    vals = [ord(c) - 32 for c in text]
    if any(not 0 <= v < 95 for v in vals):
        raise ValueError("Code 128 B takes printable ASCII only")
    check = (104 + sum(i * v for i, v in enumerate(vals, 1))) % 103
    return [int(w) for v in (104, *vals, check) for w in _C128[v]] + [2, 3, 3, 1, 1, 1, 2]


@dataclass
class Receipt:
    tokens: int
    gpu: str | None = None
    gpu_total_MiB: float | None = None
    model: str | None = None
    read: str | None = None
    prefill_s: float | None = None
    ms_per_token: float | None = None
    vram_peak_MiB: float | None = None
    host_pinned_MiB: float | None = None
    when: datetime | None = None
    run_id: str | None = None
    version: str | None = None

    @classmethod
    def from_record(cls, rec: dict, model: str | None = None, gpu_total_MiB: float | None = None) -> "Receipt":
        tokens = rec.get("prompt_tokens") or rec.get("L")
        if not tokens:
            raise ValueError("record has neither prompt_tokens nor L")
        when = rec.get("when")
        sha = hashlib.sha1(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()   # receipt No.: the record's hash
        try:
            from . import __version__ as ver
        except ImportError:
            ver = None
        return cls(tokens=int(tokens), gpu=rec.get("gpu"), gpu_total_MiB=gpu_total_MiB or rec.get("gpu_total_MiB"),
                   model=model or rec.get("model"), read=READS.get(rec.get("arm"), rec.get("arm")),
                   prefill_s=rec.get("prefill_s"), ms_per_token=rec.get("ms_per_token"),
                   vram_peak_MiB=rec.get("decode_peak_MiB"), host_pinned_MiB=rec.get("pinned_host_MiB"),
                   when=datetime.fromisoformat(when) if when else None, run_id=sha[:6].upper(), version=ver)

    # ---- shared pieces -------------------------------------------------------------------------------------
    def gpu_short(self) -> str | None:
        if not self.gpu:
            return None
        g = self.gpu
        for p in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
            g = g.removeprefix(p)
        return g.removesuffix(" GPU")

    def lines(self) -> list[tuple[str, str]]:
        out = []
        if self.prefill_s is not None:
            m, s = divmod(round(self.prefill_s), 60)
            h, m = divmod(m, 60)
            out.append(("Prefill", f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"))
        if self.ms_per_token:
            out.append(("Decode", f"{self.ms_per_token:.1f} ms/tok"))
        if self.vram_peak_MiB is not None:
            out.append(("GPU memory, peak", gib(self.vram_peak_MiB)))
        if self.host_pinned_MiB is not None:
            out.append(("System RAM, pinned", gib(self.host_pinned_MiB)))
        return out

    def barcode_text(self) -> str:
        return f"HgRT {self.run_id} $0.00" if self.run_id else "HgRT $0.00"

    def stamp(self) -> str:
        parts = [self.when.strftime("%Y-%m-%d  %H:%M") if self.when else None, f"No. {self.run_id}" if self.run_id else None]
        return "  ·  ".join(p for p in parts if p)

    # ---- terminal ------------------------------------------------------------------------------------------
    def text(self, color: bool | None = None, width: int = 40) -> str:
        if color is None:
            color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        B, D, G, R = (("\033[1m", "\033[2m", "\033[38;5;179m", "\033[0m") if color else ("", "", "", ""))
        rule, rule2 = "-" * width, "=" * width

        def row(k, v, style=""):
            return f"{style}{k}{' ' * max(1, width - len(k) - len(v))}{v}{R if style else ''}"

        def mid(s, style=""):
            return f"{style}{s.center(width).rstrip()}{R if style else ''}"

        L = ["", mid("MINERVA LABORATORIES", B), mid(f"HgRT {self.version}" if self.version else "HgRT", D)]
        if self.stamp():
            L.append(mid(self.stamp(), D))
        L.append(D + rule + R)
        for k, v in (("Machine", self.gpu_short()), ("Model", self.model), ("Read", self.read)):
            if v:
                L.append(row(k, v))
        L += [D + rule + R, row("CONTEXT", f"{self.tokens:,} tok", B)]
        L += [row(k, v) for k, v in self.lines()]
        L += [D + rule + R, row("Tokens sent to the cloud", "0"), row("Cloud fees", "0.00"), "",
              row("TOTAL CLOUD BILL", "$0.00", B + G), D + rule2 + R, mid("THANK YOU FOR KEEPING", D), mid("YOUR TOKENS AT HOME", D), ""]
        return "\n".join(L)

    # ---- svg -----------------------------------------------------------------------------------------------
    def svg(self) -> str:
        W, P = 400, 34                                  # paper width, side padding
        mono = "'JetBrains Mono','IBM Plex Mono','DejaVu Sans Mono',Menlo,Consolas,monospace"
        ink, soft, gold, paper = "#252820", "#6B6E64", "#806A20", "#FBFAF7"
        y, body = 40, []

        def t(x, yy, s, size=13, anchor="start", weight=400, fill=ink, ls=0):
            body.append(f'<text x="{x}" y="{yy}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                        f'text-anchor="{anchor}" letter-spacing="{ls}">{escape(str(s))}</text>')

        def rule(yy, dash="3 4"):
            body.append(f'<line x1="{P}" y1="{yy}" x2="{W - P}" y2="{yy}" stroke="{soft}" stroke-width="1" '
                        f'stroke-dasharray="{dash}"/>')

        owl = base64.b64encode(resources.files("hgrt").joinpath("assets/owl.png").read_bytes()).decode()
        body.append(f'<image x="{W / 2 - 36}" y="{y}" width="72" height="48.5" href="data:image/png;base64,{owl}"/>')
        y += 76
        t(W / 2, y, "MINERVA LABORATORIES", 13, "middle", 700, ls=2.6)
        y += 20
        t(W / 2, y, f"HgRT {self.version}" if self.version else "HgRT", 11, "middle", fill=soft, ls=1)
        if self.stamp():
            y += 17
            t(W / 2, y, self.stamp(), 11, "middle", fill=soft)
        y += 22
        rule(y)
        for k, v in (("MACHINE", self.gpu_short()), ("MODEL", self.model), ("READ", self.read)):
            if v:
                y += 22
                t(P, y, k, 10.5, fill=soft, ls=1.2)
                t(W - P, y, v, 12.5, "end")
        y += 18
        rule(y)
        y += 50
        t(W / 2, y, f"{self.tokens:,}", 40, "middle", 700, ls=-1)
        y += 20
        t(W / 2, y, "TOKENS OF CONTEXT", 10.5, "middle", fill=soft, ls=2)
        y += 12
        for k, v in self.lines():
            y += 24
            t(P, y, k, 12.5)
            t(W - P, y, v, 12.5, "end", 600)
        if self.vram_peak_MiB is not None and self.gpu_total_MiB:
            y += 16
            n, f = 30, self.vram_peak_MiB / self.gpu_total_MiB
            cw = (W - 2 * P) / n
            for i in range(n):
                on = (i + 0.5) / n <= f
                body.append(f'<rect x="{P + i * cw + 1:.1f}" y="{y}" width="{cw - 2:.1f}" height="9" rx="1.5" '
                            f'fill="{ink if on else "#DEDED5"}"/>')
            y += 24
            t(P, y, f"of {gib(self.gpu_total_MiB)} on this GPU", 10.5, fill=soft)
        y += 22
        rule(y)
        y += 24
        t(P, y, "Tokens sent to the cloud", 12.5)
        t(W - P, y, "0", 12.5, "end", 600)
        y += 22
        t(P, y, "Cloud fees", 12.5)
        t(W - P, y, "0.00", 12.5, "end", 600)
        y += 22
        rule(y, "none")
        y += 40
        t(P, y, "TOTAL", 15, weight=700, ls=2)
        t(W - P, y + 4, "$0.00", 38, "end", 700, fill=gold, ls=-1)
        y += 20
        t(P, y - 4, "CLOUD BILL", 10.5, fill=soft, ls=1.6)
        y += 18
        rule(y, "none")
        rule(y + 4, "none")
        y += 30
        mods = code128(self.barcode_text())               # real Code 128; quiet zone >= 10 modules each side
        mw = 4 / 3 if (sum(mods) + 20) * 4 / 3 <= W - 2 * P else (W - 2 * P) / (sum(mods) + 20)   # 4 px a module at 3x
        x = round((W / 2 - sum(mods) * mw / 2) * 3) / 3      # start on a whole pixel at 3x
        for i, m in enumerate(mods):
            if i % 2 == 0:
                body.append(f'<rect x="{x:.3f}" y="{y}" width="{m * mw:.3f}" height="46" fill="{ink}" shape-rendering="crispEdges"/>')
            x += m * mw
        y += 72
        t(W / 2, y, "THANK YOU FOR KEEPING", 11, "middle", fill=soft, ls=2)
        y += 17
        t(W / 2, y, "YOUR TOKENS AT HOME", 11, "middle", fill=soft, ls=2)
        y += 34
        H = y

        tooth, n = 10, int(W // 10)                      # torn edges top and bottom
        top = " ".join(f"L{i * tooth + tooth / 2:.0f},0 L{(i + 1) * tooth:.0f},6" for i in range(n))
        bot = " ".join(f"L{W - i * tooth - tooth / 2:.0f},{H} L{W - (i + 1) * tooth:.0f},{H - 6}" for i in range(n))
        shape = f"M0,6 {top} L{W},{H - 6} {bot} Z"
        M = 24
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W + 2 * M}" height="{H + 2 * M}" '
                f'viewBox="{-M} {-M} {W + 2 * M} {H + 2 * M}" font-family="{mono}">'
                f'<defs><filter id="s" x="-10%" y="-5%" width="120%" height="110%">'
                f'<feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#161715" flood-opacity="0.18"/></filter></defs>'
                f'<path d="{shape}" fill="{paper}" filter="url(#s)"/>' + "".join(body) + "</svg>")


def gib(mib: float) -> str:
    return f"{mib / 1024:.2f} GiB"


def write_png(svg: str, path: str, scale: int = 3) -> None:
    """SVG -> PNG with cairosvg if installed, else a local Chrome/Chromium in headless mode."""
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=svg.encode(), write_to=path, scale=scale)
        return
    except ImportError:
        pass
    chrome = next((shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if not chrome:
        raise RuntimeError("PNG export needs cairosvg (pip install cairosvg) or Chrome/Chromium; SVG works without either")
    import re
    w, h = (int(float(v)) for v in re.search(r'width="([\d.]+)" height="([\d.]+)"', svg).groups())
    with tempfile.TemporaryDirectory() as d:
        page = os.path.join(d, "r.html")
        with open(page, "w") as f:
            f.write(f'<html><body style="margin:0;background:transparent">{svg}</body></html>')
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={scale}",
                        "--default-background-color=00000000", f"--window-size={w},{h}", f"--screenshot={os.path.abspath(path)}",
                        f"file://{page}"], check=True, capture_output=True)


def load(path: str, index: int | None = None) -> dict:
    with open(path) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if not recs:
        raise ValueError(f"{path}: no records")
    return recs[-1 if index is None else index]


def main(a) -> None:
    src = a.records
    if src is None:
        from .runlog import path
        src = path()
        if not os.path.exists(src):
            raise SystemExit(f"no run records at {src}: run with HGRT_RECORD=1 (records stay on this machine), "
                             "or pass a records file")
    r = Receipt.from_record(load(src, a.index), model=a.model, gpu_total_MiB=a.gpu_total_mib)
    print(r.text())
    if a.svg or a.png:
        svg = r.svg()
        if a.svg:
            with open(a.svg, "w") as f:
                f.write(svg)
            print(f"svg: {a.svg}")
        if a.png:
            write_png(svg, a.png)
            print(f"png: {a.png}")
