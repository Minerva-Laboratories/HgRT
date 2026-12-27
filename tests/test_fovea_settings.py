"""SparsePage (glance=) and FoveaKV (fovea_code / fovea_depth / fovea_budgets) settings are separate; the old glance=
keys of FoveaKV still work, with a warning. CPU."""
import pytest

from hgrt import glance_mla as gm

KV4 = {"format": "foveakv", "bits": 4}


def test_sparsepage_keys_only():
    g = gm.glance_config({"keep": 0.3, "mode": "memory"})
    assert not set(g) & set(gm.FOVEA) and g["keep"] == 0.3
    with pytest.raises(ValueError):
        gm.glance_config({"code": "cb4"})


def test_fovea_code_from_checkpoint_and_option():
    f = gm.fovea_config(None, KV4)
    assert (f["code"], f["nesting"], f["depth"]) == ("cb4", (2, 2), 4)
    assert gm.fovea_config(None, {"bits": 6})["code"] == "cb6"
    f = gm.fovea_config({"code": "2+2+2"}, KV4)
    assert (f["code"], f["nesting"], f["depth"]) == ("cb6", (2, 2, 2), 6)
    for bad in ({"code": "2+2", "depth": 6}, {"code": "2+2", "nesting": (2, 2, 2)}, {"keep": 0.2}):
        with pytest.raises(ValueError):
            gm.fovea_config(bad, KV4)


def test_deprecated_glance_keys():
    with pytest.warns(DeprecationWarning):
        sel, fv = gm.split_glance({"keep": 0.3, "code": "cb6", "budgets": {4: 0.2}})
    assert sel == {"keep": 0.3} and fv == {"code": "cb6", "budgets": {4: 0.2}}
    with pytest.warns(DeprecationWarning):
        assert gm.fovea_config(gm.split_glance({"nesting": [2, 2, 2]})[1], KV4)["code"] == "cb6"
