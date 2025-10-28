import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from ecoli.processes.sigma_factor_competition.rpos_lifecycle import RpoS_Lifecycle


def _create_composite():
    proc = RpoS_Lifecycle({})

    processes = {"rpos": proc}
    topology = {
        "rpos": {
            "bulk": ("bulk",),
            "regulators": ("regulators",),
            "environment": ("environment",),
        }
    }
    state = {
        "bulk": {"RpoS": 100.0, "rpoS_mRNA": 0.0, "Hfq": 200.0},
        "regulators": {
            "ArcZ_sRNA": 1.0,  # activator on
            "DsrA_sRNA": 0.0,
            "RprA_sRNA": 0.0,
            "OxyS_sRNA": 0.0,
            "CyaR_sRNA": 0.0,
        },
        "environment": {"GLC": 1.0},  # rich nutrient
    }
    return Composite({"processes": processes, "topology": topology, "state": state})


def test_rpos_lifecycle_smoke_and_plot(tmp_path):
    # Build and run (Engine does not take 'timestep' kwarg)
    comp = _create_composite()
    sim = Engine(composite=comp)
    sim.update(300)  # advance 300 s with default engine timestep

    # Timeseries
    data = sim.emitter.get_timeseries()
    t = np.asarray(data["time"], dtype=float)
    assert t.size > 10

    # Extract series
    RpoS = np.asarray([data["bulk"]["RpoS"][i] for i in range(len(t))], dtype=float)
    mRNA = np.asarray(
        [data["bulk"]["rpoS_mRNA"][i] for i in range(len(t))], dtype=float
    )
    GLC = np.asarray(
        [data["environment"]["GLC"][i] for i in range(len(t))], dtype=float
    )

    # Sanity and basic behavior
    assert (
        np.isfinite(RpoS).all() and np.isfinite(mRNA).all() and np.isfinite(GLC).all()
    )
    assert RpoS.size == mRNA.size == GLC.size == t.size
    # Expect some change over time
    assert not np.allclose(RpoS, RpoS[0]) or not np.allclose(mRNA, mRNA[0])

    # Plot artifact
    out_dir = tmp_path / "rpos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rpos_timeseries.png"

    fig, axs = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    axs[0].plot(t, GLC)
    axs[0].set_ylabel("GLC")
    axs[1].plot(t, mRNA, color="tab:orange")
    axs[1].set_ylabel("rpoS mRNA")
    axs[2].plot(t, RpoS, color="tab:blue")
    axs[2].set_ylabel("RpoS")
    axs[2].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    assert out_path.exists() and out_path.stat().st_size > 0
