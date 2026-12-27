# Scripts that need a real model are run directly (see each docstring), so `python -m pytest` works on any machine:
# test_mercurius.py (prepared Mercurius-1-4B weights, HGRT_MERCURIUS_DIR) and test_serve_{fovea,spec,session}.py
# (a Mercurius-0.5 checkpoint, HGRT_MERCURIUS05).
collect_ignore = ["test_mercurius.py", "test_serve_fovea.py", "test_serve_spec.py", "test_serve_session.py",
                  "test_serve_branches.py", "test_serve_glance.py", "test_glance_blse.py", "test_glance_cb4.py"]

# HGRT_TEST_GLANCE_CODE=cb6: run the Glance tests with the 2+2+2 code (the default code is the checkpoint's: CB4 2+2
# for Mercurius-0.5). Engines built with an explicit fovea_code keep theirs.
import os as _os
if _os.environ.get("HGRT_TEST_GLANCE_CODE"):
    from hgrt import glance_mla as _gm
    _gm.FOVEA["code"] = _os.environ["HGRT_TEST_GLANCE_CODE"]
