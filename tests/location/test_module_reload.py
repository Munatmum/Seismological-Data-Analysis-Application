"""Objects kept in st.session_state must survive Streamlit re-importing a module.

Streamlit re-imports a module when its file changes while the app is running.
Instances created before that (the open project's velocity model, a cached
engine, a moment tensor) then belong to the OLD class, and isinstance() checks
against the new class fail; the model must still be accepted.
"""
import importlib
import os
import sys

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, APP)

LAYERS = {"name": "t", "layers": [{"depth_km": 0, "vp_kms": 5.8, "vs_kms": 3.36},
                                  {"depth_km": 35, "vp_kms": 8.04, "vs_kms": 4.47}]}


def test_engine_accepts_model_from_before_a_reimport():
    import modules.location.velocity as vel
    import modules.location.traveltime as tt
    old = vel.model_from_dict(LAYERS)
    importlib.reload(vel)
    importlib.reload(tt)
    assert not isinstance(old, vel.LayeredVelocityModel)       # the situation itself
    m = vel.model_from_dict(old)
    assert isinstance(m, vel.LayeredVelocityModel) and m.n_layers == old.n_layers
    eng = tt.Layered1DEngine(old, depth_max_km=40.0)
    assert eng.model.n_layers == old.n_layers


def test_beachball_accepts_tensor_from_before_a_reimport():
    import modules.mechanism.tensor as tensor
    old = tensor.MomentTensor(np.diag([1.0, -1.0, 0.0]))
    importlib.reload(tensor)
    import modules.mechanism.beachball as bb
    importlib.reload(bb)
    out = bb.beachball_polygons(old, n=61)
    assert out
