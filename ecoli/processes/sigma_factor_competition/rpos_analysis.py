import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from vivarium.core.composer import Composite
from vivarium.core.engine import Engine

from rpos_lifecycle import RpoS_Lifecycle


def create_composite():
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
            "ArcZ_sRNA": 1.0,
            "DsrA_sRNA": 0.0,
            "RprA_sRNA": 0.0,
            "OxyS_sRNA": 0.0,
            "CyaR_sRNA": 0.0,
        },
        "environment": {"GLC": 1.0},
    }
    return Composite({"processes": processes, "topology": topology, "state": state})


def main(total_time=600, out_path="out/processes/rpos/rpos_timeseries.png"):
    comp = create_composite()
    sim = Engine(composite=comp)
    sim.update(total_time)

    data = sim.emitter.get_timeseries()
    t = np.asarray(data["time"], dtype=float)
    RpoS = np.asarray([data["bulk"]["RpoS"][i] for i in range(len(t))], dtype=float)
    mRNA = np.asarray(
        [data["bulk"]["rpoS_mRNA"][i] for i in range(len(t))], dtype=float
    )
    GLC = np.asarray(
        [data["environment"]["GLC"][i] for i in range(len(t))], dtype=float
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    print(f"Saved plot to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
