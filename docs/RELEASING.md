# Release checklist

The versioned installer contains the matched SparsePage and HgRT wheels. It can be distributed independently of PyPI. The package-index route requires both project names and versions to be available.

## GitHub release assets

1. Make the pinned SparsePage revision accessible, then check that a fresh HgRT checkout can initialize that submodule.
2. Run **Prepare downloadable installer** on the reviewed HgRT revision. It builds both wheels and produces an artifact without publishing.
3. Extract the artifact. Verify `sha256sum -c SHA256SUMS` and run `python3 hgrt-install.pyz` on a clean CUDA machine. Check generation with a supported local quantized checkpoint.
4. After approval, attach the installer, both wheels and SHA256SUMS to the same GitHub release. For a release candidate, link to that release's tag directly. Reserve the latest-release link for stable builds.

## Python package index

Configure a trusted publisher for each repository using the workflow filename `publish.yml` and the corresponding environment (`testpypi` or `pypi`). Check the organization, project names and repository ownership in the index before uploading.

Use the manual publish workflow in SparsePage first, then HgRT. Rehearse on TestPyPI. Check that the HgRT dependency pin matches the uploaded SparsePage version. Once approved for PyPI, test the exact published HgRT version in a new environment with CUDA. Release candidates require a version pin or explicit prerelease selection.

Do not reuse a published version for changed artifacts. The current wheels include CUDA sources. A driver, CUDA toolkit and C++ compiler are still required for local builds.
