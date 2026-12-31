# Shared attention

Use `hgrt.glance_stack.make_paged_attention` for compressed GQA and MHA. Both model runners call it. A query group of one is MHA. Codec v2 compiles for one geometry per process, at widths 128 or 256 with one through eight query heads per KV head. Model configuration must match the active extension. The older four-lane max reduction repeats the final real head to fill its last tile. The final rank-eight scorer uses only real heads.

Whole-prompt prefill collects query statistics per window. Incremental prefill collects a global metric and retains rollback boundaries. Incremental capture fixes the graph shape at capacity because that runner cannot recapture on bucket changes. Both schedules use the same summaries, score equations, eager and captured page reads, exact window and partial merge. The legacy MoE import re-exports the incremental class.

Use `seed_policy="shared_v1"` to start all pages with a common basis. The older seed policy depends on page batch position. Set `legacy_scores=True` for older full-capacity eager reductions. Existing MoE configurations preserve that behavior. The shared factory uses live pages by default. Use the dense suffix `-shared` or MoE option `--summary-seed shared_v1` for a common basis. Dense `-legacy_scores` selects the older full-capacity reduction. MoE `--live-page-scores` selects the live-page reduction. Compare implementations using the same pages, initialization and reduction settings.

The combined GQA reader currently reads the four-bit payload of each selected page. Its optional LRU and NVMe paths cache whole records. Neither qualifies as progressive refinement with a fully offloaded archive. Keep the exact window resident. MLA has a different latent representation. Recurrent layers bypass this reader entirely.

Run `tests/test_shared_attention.py` under each desired `FOVEAKV_GQA_GROUP` in a fresh process. CUDA checks exercise the exact window, selected pages, graph replay and both prefill schedules. CPU checks cover reader identity, configuration rejection and exact agreement for matching input and numerical settings.
