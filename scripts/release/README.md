# Publish RC5

This branch distributes the two wheels from GitHub release v0.4.0rc5.
The workflow checks both hashes before handing one wheel to the upload job.
In PyPI account settings register pending publishers for both packages using
Minerva-Laboratories/HgRT, publish.yml and environment pypi.
Restrict the GitHub pypi environment to the reviewed release branch.

Run the publish workflow on release/pypi-rc5 for sparsepage first.
After it appears on PyPI, run it again for hgrt. The second run checks
that the pinned dependency from PyPI matches the GitHub wheel byte for byte.
Use a fresh Python 3.12 environment to verify the install.

```sh
python -m pip install hgrt==0.4.0rc5
python -m pip check
hgrt --help
```

Before PyPI publication, the same release is installable from GitHub.

```sh
python -m pip install --find-links https://github.com/Minerva-Laboratories/HgRT/releases/expanded_assets/v0.4.0rc5 hgrt==0.4.0rc5
```
