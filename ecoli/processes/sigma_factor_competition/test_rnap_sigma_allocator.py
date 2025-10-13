import numpy as np

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from ecoli.processes.sigma_factor_competition.rnap_sigma_allocator import (
    RNAP_Sigma_Allocator,
)


def _create_composite(initial_state=None, params=None):
    proc = RNAP_Sigma_Allocator(params or {})

    processes = {"alloc": proc}
    topology = {
        "alloc": {
            "bulk": ("bulk",),
            "environment": ("environment",),
            "competitors": ("competitors",),
            "rnap": ("rnap",),
            "transcription": ("transcription",),
        }
    }

    # Minimal default state
    state = {
        "bulk": {"RpoD": 1000.0, "RpoS": 100.0},
        "environment": {"GLC": 1.0},
        "competitors": {},
        "rnap": {},
        "transcription": {},
    }

    # Shallow merge overrides
    if initial_state:
        for k, v in initial_state.items():
            if isinstance(state.get(k), dict) and isinstance(v, dict):
                state[k].update(v)
            else:
                state[k] = v

    return Composite({"processes": processes, "topology": topology, "state": state})


def _run(total_time=120, initial_state=None, params=None):
    comp = _create_composite(initial_state=initial_state, params=params)
    sim = Engine(composite=comp)
    sim.update(total_time)
    data = sim.emitter.get_timeseries()

    t = np.asarray(data["time"], dtype=float)

    def seq(store, key, default=0.0):
        if key not in store:
            return np.full_like(t, fill_value=default, dtype=float)
        return np.asarray([store[key][i] for i in range(len(t))], dtype=float)

    rnap = data["rnap"]
    tx = data["transcription"]
    env = data["environment"]

    return {
        "t": t,
        "E_free": seq(rnap, "E_free"),
        "E_sigma70": seq(rnap, "E_sigma70"),
        "E_sigmaS": seq(rnap, "E_sigmaS"),
        "f_sigma70": seq(tx, "f_sigma70"),
        "f_sigmaS": seq(tx, "f_sigmaS"),
        "GLC": seq(env, "GLC"),
    }


def test_allocation_consistency_no_competitors():
    series = _run(total_time=60)

    # Shapes and finiteness
    t = series["t"]
    assert t.size > 5
    for k in ["E_free", "E_sigma70", "E_sigmaS", "f_sigma70", "f_sigmaS"]:
        arr = series[k]
        assert arr.size == t.size
        assert np.isfinite(arr).all()

    # Fraction sum equals bound RNAP fraction (with E_tot default)
    E_tot = 11400.0
    bound_frac = (series["E_sigma70"] + series["E_sigmaS"]) / E_tot
    frac_sum = series["f_sigma70"] + series["f_sigmaS"]

    assert np.allclose(frac_sum, bound_frac, rtol=1e-6, atol=1e-9)
    # Fractions are within [0,1]
    assert np.all((frac_sum >= -1e-9) & (frac_sum <= 1 + 1e-9))


def test_stress_biases_sigmaS_with_alpha():
    # Enable stress coupling to favor σS under stress
    params = {"alpha_affinity": {"RpoD": 0.0, "RpoS": 2.0}}

    # Rich vs starved
    rich = _run(
        total_time=120, initial_state={"environment": {"GLC": 1.0}}, params=params
    )
    starved = _run(
        total_time=120, initial_state={"environment": {"GLC": 0.0}}, params=params
    )

    fS_rich = rich["f_sigmaS"][-1]
    fS_starved = starved["f_sigmaS"][-1]
    f70_rich = rich["f_sigma70"][-1]
    f70_starved = starved["f_sigma70"][-1]

    # Under stress, σS should claim more RNAP; σ70 less
    assert fS_starved > fS_rich
    assert f70_starved < f70_rich


def test_competitor_reduces_free_fraction():
    # Add a strong competitor that sequesters core (e.g., large pool / small Kd)
    params = {"competitor_Kd": {"DNA_ns": 1.0}}
    init_no_comp = {"environment": {"GLC": 1.0}, "competitors": {"DNA_ns": 0.0}}
    init_with_comp = {"environment": {"GLC": 1.0}, "competitors": {"DNA_ns": 1e5}}

    no_comp = _run(total_time=60, initial_state=init_no_comp, params=params)
    with_comp = _run(total_time=60, initial_state=init_with_comp, params=params)

    # Free RNAP should be lower with competitor present
    assert with_comp["E_free"][-1] < no_comp["E_free"][-1]

    # The relative split among sigmas should not invert purely due to competitor
    # (both fractions may decrease in magnitude but ordering should remain)
    assert (no_comp["f_sigmaS"][-1] <= no_comp["f_sigma70"][-1]) == (
        with_comp["f_sigmaS"][-1] <= with_comp["f_sigma70"][-1]
    )


def test_nutrient_level_override_path():
    # Use nutrient_level override instead of GLC
    rich = _run(total_time=60, initial_state={"environment": {"nutrient_level": 1.0}})
    starved = _run(
        total_time=60, initial_state={"environment": {"nutrient_level": 0.0}}
    )

    # With default alpha_affinity all zeros, allocation should be identical regardless of stress
    # So f_sigmaS should be approximately equal
    assert np.isclose(
        rich["f_sigmaS"][-1], starved["f_sigmaS"][-1], rtol=1e-6, atol=1e-9
    )
