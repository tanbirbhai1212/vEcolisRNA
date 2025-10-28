# Python
def run_plot(config, data):
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    N = len(data["time"])
    timestep = config["time_step"]
    inits_by_TU = np.stack(data["listeners"]["rnap_data"]["rna_init_event"][1:])
    synth_probs = np.array(
        data["listeners"]["rna_synth_prob"]["actual_rna_synth_prob"][1:]
    )

    # plot synthesis probabilities over time
    plt.subplot(2, 2, 1)
    prev = np.zeros(N - 1)
    for TU in range(synth_probs.shape[1]):
        plt.bar(data["time"][1:], synth_probs[:, TU], bottom=prev, width=timestep)
        prev += synth_probs[:, TU]
    plt.xlabel("Time (s)")
    plt.ylabel("Probability of Synthesis")
    plt.title("Theoretical Synthesis Probabilities over Time")

    # plot actual probability of synthesis for each RNA
    plt.subplot(2, 2, 2)
    probs = np.sum(inits_by_TU, axis=0) / np.sum(inits_by_TU)
    prev = 0
    for i in range(len(probs)):
        prob = probs[i]
        plt.bar([0], [prob], bottom=prev, width=1)
        plt.text(i / len(probs) - 0.5, prev + prob / 2, config["rna_data"][i][0])
        prev += prob
    plt.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    plt.ylabel("Probability")
    plt.title("Actual Probability of Synthesis by TU")

    # plot which RNAs are transcribed
    plt.subplot(2, 2, 3)
    prev = np.zeros(N - 1)
    for TU in range(inits_by_TU.shape[1]):
        plt.bar(data["time"][1:], inits_by_TU[:, TU], bottom=prev, width=timestep)
        prev += inits_by_TU[:, TU]
    plt.xlabel("Time (s)")
    plt.ylabel("Transcripts")
    plt.title("Transcripts over time, for all TUs")

    # plot which RNAs are transcribed, grouped by mRNA/tRNA/rRNA
    plt.subplot(2, 2, 4)
    grouped_inits = np.concatenate(
        [
            [np.sum(inits_by_TU[:, config["idx_tRNA"]], axis=1)],
            [np.sum(inits_by_TU[:, config["idx_mRNA"]], axis=1)],
            [np.sum(inits_by_TU[:, config["idx_rRNA"]], axis=1)],
        ]
    ).T

    prev = np.zeros(N - 1)
    for TU in range(grouped_inits.shape[1]):
        plt.bar(data["time"][1:], grouped_inits[:, TU], bottom=prev, width=timestep)
        prev += grouped_inits[:, TU]
    plt.xlabel("Time (s)")
    plt.ylabel("Transcripts")
    plt.title("Transcripts over time by RNA type")
    plt.legend(
        ["tRNA", "mRNA", "rRNA"],
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        borderaxespad=0.0,
    )

    plt.subplots_adjust(hspace=0.5, wspace=0.25)
    fig = plt.gcf()
    fig.set_size_inches(10, 6)

    # Ensure output directory exists, then save and close
    out_path = Path("out/migration/transcript_initiation_toy_model.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
from transcript_initiation import test_transcript_initiation

if __name__ == "__main__":
    config, data = test_transcript_initiation(return_data=True)
    run_plot(config, data)
    print("Saved to out/migration/transcript_initiation_toy_model.png")