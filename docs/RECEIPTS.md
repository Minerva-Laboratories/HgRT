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

## Planned: HgRT Wrapped (end of year)

A native year-in-review built from the same records: total tokens read locally, the longest context, hours of decode, the most-used model and GPU, and the year's total cloud bill ($0.00).

To make this possible, runs would append their records to a local file under the user's data directory, opt-in. Nothing is ever uploaded; Wrapped reads only that file. Target: December 2027.
