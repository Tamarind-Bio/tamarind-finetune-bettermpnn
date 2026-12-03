# Vendored, unmodified: Tamarind-Bio/tamarind-tools-bettermpnn @ bettermpnn/generate.py @ f60cfc49564ac6972558d91c0d72ccd8b3c6c58a (open PR #2, branch azam/bettermpnn-generate-mode). MIT, BetterMPNN Authors (fork of Terry-Wang-Lynx/BetterMPNN);
# licence text in bettermpnn/LICENSE.
"""Sample sequences from a finished checkpoint, with no structure predictor.

Both existing modes score every variant with a cofold, which costs minutes per sequence.
Running a FINISHED checkpoint does not need that: the point is which sequences the trained
policy now prefers, and the policy answers that itself. Each sequence is scored by the
model's own mean log-probability over the designed positions, so the ranking comes from
the thing that was trained rather than from a second model.

This is why the caller must not build an Environment for this path: there is nothing to
predict, and constructing one would reintroduce the per-variant cost the mode exists to
avoid.
"""

import csv
import logging
import os

import torch

logger = logging.getLogger(__name__)

CSV_NAME = "sequences.csv"


def score_sequences(mpnn, samples) -> list[float]:
    """Mean log-probability over DESIGNED positions, one per sampled sequence."""
    with torch.no_grad():
        logps = mpnn.compute_log_probs(samples)
        mask = mpnn.loss_mask(samples)
        designed = mask.sum(dim=1)
        # A row with nothing designed would divide to a constant, which is this repo's
        # own silent-failure class: a plausible number that varies with nothing. Refuse.
        if bool((designed <= 0).any()):
            raise ValueError(
                "At least one sampled sequence has zero designed positions, so it cannot be "
                "scored. Check that `chain` names a real chain and that design.redesign_residues "
                "matches residues on it."
            )
        return ((logps * mask).sum(dim=1) / designed).tolist()


def generate_sequences(mpnn, config) -> list[dict]:
    """Sample `config.num_sequences` sequences for the design chain and score each."""
    n = config.num_sequences
    if n < 1:
        raise ValueError(f"num_sequences must be >= 1 (got {n})")

    design_positions = config.design.get_redesign_positions(config.chain)
    logger.info(
        "Generating %d sequence(s) for chain %s of %s at temperature %s",
        n, config.chain, config.pdb, config.temperature,
    )
    samples = mpnn.sample(
        config.pdb, config.chain, n, config.temperature,
        design_positions=design_positions if design_positions else None,
    )
    scores = score_sequences(mpnn, samples)

    rows, seen = [], {}
    for i, (seq, score) in enumerate(zip(samples.sequences, scores)):
        first = seen.setdefault(seq, i)
        rows.append({
            "design_id": f"design_{i}",
            "sequence": seq,
            "score": round(float(score), 6),
            "sequence_length": len(seq),
            # Sampling with replacement repeats sequences, more so at low temperature.
            # Reporting the repeat beats silently dropping it, which would return fewer
            # rows than the user asked for with nothing saying why.
            "duplicate_of": "" if first == i else f"design_{first}",
        })

    rows.sort(key=lambda r: r["score"], reverse=True)
    distinct = len(seen)
    logger.info("Generated %d sequence(s), %d distinct", len(rows), distinct)
    if distinct < len(rows):
        logger.warning(
            "%d of %d sampled sequences are repeats; raise temperature or num_sequences "
            "for more diversity", len(rows) - distinct, len(rows),
        )
    return rows


def write_sequences_csv(rows: list[dict], output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, CSV_NAME)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["design_id", "sequence", "score", "sequence_length", "duplicate_of"],
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d row(s) to %s", len(rows), path)
    return path


def run_generate(mpnn, config) -> str:
    return write_sequences_csv(generate_sequences(mpnn, config), config.output_dir)
