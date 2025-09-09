# sRNA_regulation.py
# A minimal, self-contained RNA interference simulation with deterministic RNG.
# It demonstrates sRNA binding to target mRNA to form duplexes and updates counts over steps.
import numpy as np
import warnings

from vivarium.core.process import Process
from vivarium.core.engine import Engine

from ecoli.library.schema import numpy_schema, bulk_name_to_idx, counts, attrs
from ecoli.processes.registries import topology_registry
from ecoli.processes.unique_update import UniqueUpdate

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple




class RnaInterference:
    """
    Minimal RNA interference process:
    - sRNA species bind target mRNA species to form duplex species.
    - We simulate binding as binomial events per step using provided binding probabilities.
    - Counts are tracked in a single "bulk" vector with an accompanying id->index map.

    Attributes exposed for testing/demo:
    - name: process name
    - topology: expected port layout (documentary for this minimal example)
    - defaults: default parameters
    - indices for sRNA, target, and duplex species within bulk array
    """

    # Public identifiers and process metadata
    name: str = "rna_interference"
    topology: Dict[str, Tuple[str, ...]] = {
        # In a richer engine, ports map to stores.
        # Kept here for documentation; not enforced.
        "bulk": ("counts",),
        "random": ("rng",),
    }
    defaults: Dict[str, float] = {
        "binding_prob_per_step": 0.05,  # default if not overwritten per pair
    }

    def __init__(
        self,
        srna_ids: List[str],
        target_ids: List[str],
        duplex_ids: List[str],
        binding_probs: Dict[Tuple[str, str], float] | None = None,
        rng: np.random.Generator | None = None,
        bulk_ids: List[str] | None = None,
    ) -> None:
        """
        Initialize the process.

        Args:
            srna_ids: sRNA species ids.
            target_ids: target mRNA species ids.
            duplex_ids: duplex species ids (one per (sRNA, target) pair or per sRNA depending on model).
            binding_probs: map of (sRNA_id, target_id) -> probability per step (0..1).
                           If not provided, defaults are used.
            rng: numpy Generator for determinism.
            bulk_ids: the universe of molecule ids tracked in the bulk vector. If omitted,
                      it is inferred as the union of sRNA, target, duplex ids.
        """
        self.srna_ids = list(srna_ids)
        self.target_tu_ids = list(target_ids)
        self.duplex_ids = list(duplex_ids)

        if bulk_ids is None:
            universe = list(dict.fromkeys(self.srna_ids + self.target_tu_ids + self.duplex_ids))
        else:
            universe = list(bulk_ids)

        self.bulk_ids = universe
        self.id_to_index: Dict[str, int] = {mid: i for i, mid in enumerate(self.bulk_ids)}

        # Pre-compute indices for fast vectorized updates
        self.srna_idx = np.array([self.id_to_index[x] for x in self.srna_ids], dtype=np.int64)
        self.target_idx = np.array([self.id_to_index[x] for x in self.target_tu_ids], dtype=np.int64)
        self.duplex_idx = np.array([self.id_to_index[x] for x in self.duplex_ids], dtype=np.int64)

        # Probabilities per (sRNA, target) pair in a dense matrix
        self.binding_probs = np.full((len(self.srna_ids), len(self.target_tu_ids)),
                                     self.defaults["binding_prob_per_step"], dtype=np.float64)
        if binding_probs:
            for (s, t), p in binding_probs.items():
                if s in self.srna_ids and t in self.target_tu_ids:
                    si = self.srna_ids.index(s)
                    ti = self.target_tu_ids.index(t)
                    self.binding_probs[si, ti] = float(p)

        # RNG
        self.random_state: np.random.Generator = rng if rng is not None else np.random.default_rng(0)

        # Sanity checks
        if len(self.duplex_ids) not in (len(self.srna_ids), len(self.srna_ids) * len(self.target_tu_ids)):
            raise ValueError(
                "duplex_ids must be either one per sRNA (len == len(srna_ids)) "
                "or one per (sRNA,target) pair (len == len(srna_ids) * len(target_tu_ids))."
            )

        # If duplex are per sRNA only, we will collapse all target bindings into the same duplex species for that sRNA.
        self.duplex_per_pair = (len(self.duplex_ids) == len(self.srna_ids) * len(self.target_tu_ids))

    def ports_schema(self) -> Dict[str, Dict]:
        """
        Documentation method for expected inputs/outputs.
        """
        return {
            "bulk": {
                "ids": list(self.bulk_ids),
                "dtype": "int64",
                "non_negative": True,
            },
            "random": {
                "seed": "optional int",
            },
        }

    def next_update(self, bulk: np.ndarray) -> np.ndarray:
        """
        Compute the next counts after one simulation step.

        Args:
            bulk: 1D vector of counts corresponding to self.bulk_ids.

        Returns:
            A new bulk vector with updates applied.
        """
        if bulk.ndim != 1 or bulk.shape[0] != len(self.bulk_ids):
            raise ValueError("bulk must be a 1D array matching bulk_ids length")

        # Current counts
        srna_counts = bulk[self.srna_idx].astype(np.int64, copy=False)
        target_counts = bulk[self.target_idx].astype(np.int64, copy=False)

        if srna_counts.size == 0 or target_counts.size == 0:
            return bulk.copy()

        # Compute potential pairs available: outer min along pairings
        # For each pair (i, j): available events are limited by counts of sRNA_i and target_j.
        # We will sample bindings up to that min using a binomial with probability p_ij.
        S = srna_counts[:, None]
        T = target_counts[None, :]
        pair_capacity = np.minimum(S, T)

        # If there is no capacity, return early
        if np.all(pair_capacity == 0):
            return bulk.copy()

        probs = self.binding_probs
        probs = np.clip(probs, 0.0, 1.0)

        # Sample bindings for each pair; use small trick: if capacity is large and p small, binomial is fine.
        # We vectorize by flattening then reshaping.
        flat_capacity = pair_capacity.ravel()
        flat_probs = probs.ravel().astype(np.float64)

        # To avoid binomial for zeros (faster)
        nonzero_mask = flat_capacity > 0
        bindings_flat = np.zeros_like(flat_capacity, dtype=np.int64)
        if np.any(nonzero_mask):
            sampled = self.random_state.binomial(n=flat_capacity[nonzero_mask], p=flat_probs[nonzero_mask])
            bindings_flat[nonzero_mask] = sampled
        bindings = bindings_flat.reshape(pair_capacity.shape)

        # Ensure we do not over-consume beyond available counts per species by limiting row/col totals
        # First limit per-target per sRNA is OK (already <= min), but multiple targets for one sRNA can exceed its total if summed;
        # likewise for targets receiving from multiple sRNAs. We enforce via iterative capping.
        # For this minimal model, a single pass of proportional capping is sufficient for typical step sizes.
        srna_used = bindings.sum(axis=1)
        target_used = bindings.sum(axis=0)

        # Cap by sRNA totals
        over_srna = srna_used > srna_counts
        if np.any(over_srna):
            scale = np.ones_like(srna_used, dtype=np.float64)
            scale[over_srna] = np.divide(srna_counts[over_srna], srna_used[over_srna], where=srna_used[over_srna] > 0)
            bindings = np.floor(bindings * scale[:, None]).astype(np.int64, copy=False)

        # Recompute and cap by target totals
        srna_used = bindings.sum(axis=1)
        target_used = bindings.sum(axis=0)
        over_target = target_used > target_counts
        if np.any(over_target):
            scale_t = np.ones_like(target_used, dtype=np.float64)
            scale_t[over_target] = np.divide(target_counts[over_target], target_used[over_target], where=target_used[over_target] > 0)
            bindings = np.floor(bindings * scale_t[None, :]).astype(np.int64, copy=False)

        # Final used counts
        srna_used = bindings.sum(axis=1)
        target_used = bindings.sum(axis=0)

        # Prepare updates
        new_bulk = bulk.copy()
        # Consume sRNAs and targets
        np.subtract.at(new_bulk, self.srna_idx, srna_used)
        np.subtract.at(new_bulk, self.target_idx, target_used)

        # Produce duplexes
        if self.duplex_per_pair:
            # One duplex species per (sRNA, target) pair in row-major order:
            # index = i * n_targets + j
            n_t = len(self.target_tu_ids)
            produced = bindings.reshape(-1)
            for i in range(bindings.shape[0]):
                for j in range(bindings.shape[1]):
                    d_index = i * n_t + j
                    if produced[d_index] > 0:
                        di = self.duplex_idx[d_index]
                        new_bulk[di] += produced[d_index]
        else:
            # One duplex per sRNA; collapse across targets
            produced_per_srna = bindings.sum(axis=1)
            np.add.at(new_bulk, self.duplex_idx, produced_per_srna)

        # Enforce non-negativity
        if np.any(new_bulk < 0):
            raise AssertionError("Negative counts after update, which should be impossible.")

        return new_bulk


@dataclass
class SimulationConfig:
    steps: int = 20
    seed: int = 1
    # Default IDs for a toy example
    srna_ids: Tuple[str, ...] = ("sRNA_A", "sRNA_B")
    target_ids: Tuple[str, ...] = ("mRNA_X", "mRNA_Y", "mRNA_Z")
    # One duplex per (sRNA, target) pair -> 2 * 3 = 6 duplexes
    duplex_ids: Tuple[str, ...] = (
        "duplex_A_X", "duplex_A_Y", "duplex_A_Z",
        "duplex_B_X", "duplex_B_Y", "duplex_B_Z",
    )
    # Binding probabilities per step
    binding_probs: Dict[Tuple[str, str], float] = None  # filled in __post_init__


def test_rna_interference() -> None:
    """
    A simple test to ensure mass conservation (sRNA + mRNA -> duplex) and that
    counts update deterministically with fixed RNG.
    """
    cfg = SimulationConfig()
    if cfg.binding_probs is None:
        cfg.binding_probs = {
            ("sRNA_A", "mRNA_X"): 0.10,
            ("sRNA_A", "mRNA_Y"): 0.02,
            ("sRNA_A", "mRNA_Z"): 0.01,
            ("sRNA_B", "mRNA_X"): 0.05,
            ("sRNA_B", "mRNA_Y"): 0.08,
            ("sRNA_B", "mRNA_Z"): 0.03,
        }

    rng = np.random.default_rng(cfg.seed)

    # Compose full id universe
    bulk_ids = list(cfg.srna_ids + cfg.target_ids + cfg.duplex_ids)
    id_to_index = {mid: i for i, mid in enumerate(bulk_ids)}

    # Initial counts
    init_counts = {
        "sRNA_A": 120,
        "sRNA_B": 80,
        "mRNA_X": 100,
        "mRNA_Y": 60,
        "mRNA_Z": 40,
        # duplexes start at 0
        "duplex_A_X": 0,
        "duplex_A_Y": 0,
        "duplex_A_Z": 0,
        "duplex_B_X": 0,
        "duplex_B_Y": 0,
        "duplex_B_Z": 0,
    }
    bulk = np.zeros(len(bulk_ids), dtype=np.int64)
    for k, v in init_counts.items():
        bulk[id_to_index[k]] = v

    proc = RnaInterference(
        srna_ids=list(cfg.srna_ids),
        target_ids=list(cfg.target_ids),
        duplex_ids=list(cfg.duplex_ids),
        binding_probs=cfg.binding_probs,
        rng=rng,
        bulk_ids=bulk_ids,
    )

    # Totals before
    total_before = int(bulk.sum())

    steps = 10
    for _ in range(steps):
        bulk = proc.next_update(bulk)

    total_after = int(bulk.sum())

    # Mass conservation check:
    # Each binding consumes 1 sRNA + 1 mRNA and produces 1 duplex (net -1),
    # but here we are tracking all molecules uniformly; to preserve "mass"
    # in this toy model, we count duplex with weight 2.
    # Therefore, a better invariant is:
    #   1*sRNA + 1*mRNA + 0*duplex is NOT conserved,
    # but
    #   1*sRNA + 1*mRNA + 2*duplex is conserved.
    # We verify that invariant.
    srna_sum = sum(bulk[id_to_index[x]] for x in cfg.srna_ids)
    mrna_sum = sum(bulk[id_to_index[x]] for x in cfg.target_ids)
    duplex_sum = sum(bulk[id_to_index[x]] for x in cfg.duplex_ids)
    invariant_after = srna_sum + mrna_sum + 2 * duplex_sum

    # Compute invariant before
    srna_before = init_counts["sRNA_A"] + init_counts["sRNA_B"]
    mrna_before = init_counts["mRNA_X"] + init_counts["mRNA_Y"] + init_counts["mRNA_Z"]
    duplex_before = 0
    invariant_before = srna_before + mrna_before + 2 * duplex_before

    assert invariant_after == invariant_before, "Invariant not conserved"

    # Basic sanity expectations
    assert duplex_sum > 0, "No duplex formed"
    assert srna_sum < srna_before, "sRNA did not decrease"
    assert mrna_sum < mrna_before, "mRNA did not decrease"

    # total_after can be <= total_before because duplex are still counted as single entries in raw sum
    assert total_after <= total_before, "Unexpected total count increase"

    # If we reach here, the test passed
    print("test_rna_interference: PASSED")


def main(argv: List[str] | None = None) -> int:
    """
    Run a small demo simulation and print the results.
    """
    cfg = SimulationConfig()
    if cfg.binding_probs is None:
        cfg.binding_probs = {
            ("sRNA_A", "mRNA_X"): 0.10,
            ("sRNA_A", "mRNA_Y"): 0.02,
            ("sRNA_A", "mRNA_Z"): 0.01,
            ("sRNA_B", "mRNA_X"): 0.05,
            ("sRNA_B", "mRNA_Y"): 0.08,
            ("sRNA_B", "mRNA_Z"): 0.03,
        }

    rng = np.random.default_rng(cfg.seed)

    all_ids = list(cfg.srna_ids + cfg.target_ids + cfg.duplex_ids)
    id_to_index = {mid: i for i, mid in enumerate(all_ids)}
    bulk = np.zeros(len(all_ids), dtype=np.int64)

    # Demo initial counts
    demo_counts = {
        "sRNA_A": 50,
        "sRNA_B": 50,
        "mRNA_X": 80,
        "mRNA_Y": 40,
        "mRNA_Z": 30,
        "duplex_A_X": 0,
        "duplex_A_Y": 0,
        "duplex_A_Z": 0,
        "duplex_B_X": 0,
        "duplex_B_Y": 0,
        "duplex_B_Z": 0,
    }
    for k, v in demo_counts.items():
        bulk[id_to_index[k]] = v

    proc = RnaInterference(
        srna_ids=list(cfg.srna_ids),
        target_ids=list(cfg.target_ids),
        duplex_ids=list(cfg.duplex_ids),
        binding_probs=cfg.binding_probs,
        rng=rng,
        bulk_ids=all_ids,
    )

    steps = 20
    print("Initial counts:")
    for k in all_ids:
        print(f"  {k}: {bulk[id_to_index[k]]}")

    for step in range(1, steps + 1):
        bulk = proc.next_update(bulk)
        if step % 5 == 0 or step == steps:
            print(f"\nAfter step {step}:")
            for k in all_ids:
                print(f"  {k}: {bulk[id_to_index[k]]}")

    return 0


if __name__ == "__main__":
    # Run tests then demo
    test_rna_interference()
    sys.exit(main(sys.argv[1:]))