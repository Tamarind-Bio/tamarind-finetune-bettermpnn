"""A stand-in reward environment for the CPU smoke test. NOT the Protenix reward.

It scores a sequence by the fraction of helix-favouring residues, deterministically, so the real GRPO loop (ProteinMPNN sampling,
log-probabilities, advantages, the Adam update, the vendored trainer, the tracking hook) runs end to end without a structure
predictor. Setting STUB_FAIL=1 makes every variant fail the way the real environment reports a failed fold (metrics["error"]); STUB_EQUAL=1
makes every variant score the same.
"""

import os

from bettermpnn.environment.base import Environment, EvalResult

HELIX_FORMERS = set("AELMQKR")


class StubEnvironment(Environment):
    def __init__(self, env_config, **kwargs):
        self.kwargs = kwargs
        self.calls = 0
        # the real environment's layout: <output_dir>/af3_inputs|af3_predictions/step_<s>_variant_<i>
        self.input_dir = os.path.join(kwargs["output_dir"], "af3_inputs")
        self.prediction_dir = os.path.join(kwargs["output_dir"], "af3_predictions")

    def validate_design_chain(self, chain):
        return None

    def evaluate(self, sequence, step=0, variant=0):
        self.calls += 1
        if os.environ.get("STUB_FAIL") == "1":
            return EvalResult(score=0.0, metrics={"error": "prediction_failed"})
        helix = sum(c in HELIX_FORMERS for c in sequence) / max(len(sequence), 1)
        if os.environ.get("STUB_EQUAL") == "1":
            helix = 0.5  # every variant scores alike: the advantages are zero
        job = f"step_{step}_variant_{variant}"
        for root, name in ((self.input_dir, "input.json"), (self.prediction_dir, "model.cif")):
            os.makedirs(os.path.join(root, job), exist_ok=True)
            with open(os.path.join(root, job, name), "w") as handle:
                handle.write(f"{job} {sequence}\n")
        return EvalResult(
            score=helix,
            structure_path=os.path.join(self.prediction_dir, job, "model.cif"),
            metrics={"iptm": helix, "ptm": 0.5 + helix / 2, "mean_pae": 20.0 * (1 - helix), "has_clash": 0.0, "ranking_score": helix},
        )
