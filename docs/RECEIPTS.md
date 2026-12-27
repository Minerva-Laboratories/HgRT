# Run receipts

`python -m hgrt receipt RECORDS.jsonl [--index N] [--model NAME] [--svg out.svg] [--png out.png]`

This prints one run record as a till receipt, in the terminal and as a shareable SVG or PNG. A record is one JSON line in the format `experiments/mercurius05/long_eval.py` writes.

The fields used are:
- `prompt_tokens` or `L`
- `prefill_s`
- `ms_per_token`
- `decode_peak_MiB`
- `pinned_host_MiB`
- `gpu`, `arm`, `when`
- optionally `model` and `gpu_total_MiB`

A field the record doesn't have is left off the receipt. Nothing is estimated.

- **Receipt No.:** the first 6 hex digits of the SHA-1 of the record, so each run gets its own number.
- **Barcode:** a real Code 128 (set B) that reads `HgRT <No.> $0.00`. It was checked against python-barcode and decoded with zxing-cpp from the PNG at 2x and 3x scale. At 1x (1.33 px a module) it is too fine to scan, so PNGs default to 3x.
- **PNG export:** uses cairosvg if it is installed, otherwise a local Chrome or Chromium. SVG needs neither.

## Your own runs

To keep local run records, set `HGRT_RECORD=1` (or set `engine.record = True`). Each `PackedMercuriusEngine.generate` call then appends one line to `$HGRT_RUNLOG`, which defaults to `$XDG_DATA_HOME/hgrt/runs.jsonl` and otherwise to `~/.local/share/hgrt/runs.jsonl`.

`python -m hgrt receipt` with no file prints the last one.

What a record holds:
- prompt and output token counts;
- prefill seconds and decode ms/token;
- GPU memory: prefill peak, decode peak and total;
- pinned host memory of the attention caches;
- the read, the model name, the GPU name and a timestamp.

It never holds the prompt, the output, or a hash of either. Recording is off by default, and when it's off `generate` behaves exactly as before.

## Planned: HgRT Wrapped (end of year)

A native year-in-review built from the same records: total tokens read locally, the longest context, hours of decode, the most-used model and GPU, and the year's total cloud bill ($0.00).

It would read only the local run log above, which is opt-in. Nothing is ever uploaded. Target: December 2027.
