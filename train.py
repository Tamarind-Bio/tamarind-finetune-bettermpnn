"""BetterMPNN RL sequence optimization: GRPO finetuning of ProteinMPNN against a Protenix co-folding reward, with live metrics.

Port of the built-in `bettermpnn-finetune` tool (tamarind-utils @ 902329d6f: run_scripts/run_bettermpnn.py) and of its
`bettermpnn-inference` counterpart, reporting through tm_track. The training loop is the vendored `bettermpnn` package
(rl/trainer.py, unmodified); this file adds the decorators, the per-step metric hook (a subclass of its Trainer, one override of
_train_step), the one registered checkpoint and the predictor. See the README: the Protenix reward needs an image this repo only
describes (Dockerfile: UNBUILT).

Torch and the bettermpnn package are imported inside the functions that use them, so importing this module (the platform reads
the decorators without running it) and the contract tests need only the SDK and PyYAML.
"""

import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import tamarind as tm

import bettermpnn_job as job
import tm_track

CHECKPOINT_FILE = "mpnn_final.pt"  # the name the built-in inference tool stages


@tm.training_run(
    gpu="L40S",          # the built-in tool's resources (resource-configs.prod.yaml: bettermpnn-finetune, L40S / 24Gi / cpu 3)
    memory="24Gi",
    cpu=3,
    timeout_hours=16,    # the built-in default hard timeout; 40 steps take about 7.6 h (up to ~13 h with a ligand), see the README
    hyperparameters={
        # Same names, defaults and bounds as the built-in form (job_settings.js `bettermpnn-finetune`). The built-in caps non-Premium
        # accounts at 11 steps; a custom tool has no such tier, the platform's timeout is the cap.
        "steps": tm.Int(
            40, 1, 40,
            display_name="Optimization Steps",
            description="GRPO steps. Each step scores 8 designs with a Protenix co-fold (about 85 s each on one L40S, 100 s with a ligand).",
        ),
        "temperature": tm.Float(
            0.3, 0.01, 1.0,
            display_name="Sampling Temperature",
            description="ProteinMPNN sampling temperature while training. Lower is greedier.",
        ),
        "seed": tm.Int(
            None, 0, 4294967295,
            display_name="Random Seed",
            description="Leave blank for a nondeterministic run. A seed makes the sampling reproducible; the Protenix reward may still vary.",
        ),
    },
    # No held-out data: one scaffold, one reward. The metric the loop optimises is the training reward, so runs are ranked on
    # that training signal (8 designs per step: noisy).
    objective=("train/mean_reward", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "train/mean_reward"},
        {"type": "curve", "metric": "train/max_reward"},
        {"type": "curve", "metric": "train/min_reward"},
        {"type": "curve", "metric": "train/iptm"},
        {"type": "curve", "metric": "train/mean_pae"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "train/kl"},
        {"type": "distribution", "metric": "train/mean_reward"},
        {"type": "scatter", "metric": "train/mean_reward", "x": "temperature"},
    ],
)
def main():
    hp = tm.hyperparameters()
    pdb = _input_path("inputFile")
    chain = (_text("chain") or "A").strip()
    smiles = _text("ligandSmiles")
    out_dir = Path(tm.run_dir())
    try:
        if not pdb or not os.path.exists(pdb):
            raise job.InputError("The input structure was not found. Upload a PDB file with the designed chain and its target.")
        job.check_structure(pdb, chain)
        job.check_protenix_data()
        aligned = job.staged_target_alignments()
        config_path = _write_train_config(pdb, chain, smiles, hp, out_dir, aligned)
    except job.InputError as exc:
        print(f"[bettermpnn] input error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
    sidecar = {
        "baseModel": "proteinmpnn",
        "chain": chain,
        "scaffold_sha256": _sha256(pdb),
        "scaffold_residues": _residue_count(pdb),
        "design_chain_length": job.mpnn_chain_lengths(pdb)[chain],  # the length of the sequences it samples (gaps included)
        "hyperparameters": hp,
        "weights_file": CHECKPOINT_FILE,
        "note": "mpnn_final.pt is the policy after the last GRPO update; it is only meaningful for the scaffold it was trained on.",
    }
    # The weights GRPO starts from and updates (Dockerfile: dauparas/ProteinMPNN vanilla_model_weights/v_48_020.pt).
    # Protenix is the reward model only: it is never trained.
    tm.base_model("ProteinMPNN v_48_020")
    run_grpo(config_path, sidecar)


def _write_train_config(pdb, chain, smiles, hp, out_dir, aligned) -> str:
    cfg = job.build_finetune_config(
        pdb, chain, smiles, hp.get("steps", 40), hp.get("temperature", 0.3), hp.get("seed"),
        str(out_dir), str(out_dir / "work"), aligned,
    )
    return job.write_config(cfg, out_dir / "work" / "bettermpnn_config.yaml")


# --------------------------------------------------------------------------------------------- the loop and its reporting


def set_seed(seed: int) -> None:
    """bettermpnn/cli.py set_seed (the cli itself is not vendored): Python, NumPy and torch RNGs."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _policy_vector(mpnn):
    """A copy of every ProteinMPNN parameter as one vector, to tell whether a step changed the policy."""
    import torch

    return torch.cat([p.detach().flatten().clone() for p in mpnn.model.parameters()])


def discard_fold_outputs(env, step: int, variants: int) -> None:
    """Delete one step's per-variant fold directories: the Protenix input (`af3_inputs/step_<s>_variant_<i>`) and prediction
    (`af3_predictions/step_<s>_variant_<i>`) of every variant.

    The vendored trainer honours `cleanup_predictions` (true by default: "delete prediction files after extracting results") for the
    decoy folds only, so a run leaves every target fold on disk: a full data JSON per sample (about 10 MB for a 410-token complex, by
    the size of one token-pair matrix) times Protenix's default five samples times 8 variants times 40 steps, against the 20 GiB output
    volume. Called after the step, by when the trainer has copied the best variant's structure into `step<N>_best_var<i>` and read every
    score it needs; nothing later reads these directories (they are not registered).
    """
    for i in range(variants):
        for root in (getattr(env, "prediction_dir", None), getattr(env, "input_dir", None)):
            if root:
                shutil.rmtree(os.path.join(root, f"step_{step}_variant_{i}"), ignore_errors=True)


def _tracked_trainer():
    """Trainer subclass that reports each step. Built lazily: it subclasses a class that imports torch."""
    import torch

    from bettermpnn.rl.trainer import Trainer

    class TrackedTrainer(Trainer):
        """The vendored trainer with two hooks after each step's sample -> score -> update: log what the step returned, and delete
        the step's fold directories (`discard_fold_outputs`) when `cleanup_predictions` is on."""

        def _train_step(self, step: int) -> dict:
            started = time.time()
            before = _policy_vector(self.mpnn)
            result = super()._train_step(step)
            # `updated` only says an optimizer step ran. With every variant scored alike the advantages are all zero, and while the
            # policy still equals the reference the KL term is zero too: the gradient is exactly zero and Adam changes nothing.
            result["policy_moved"] = not torch.equal(before, _policy_vector(self.mpnn))
            if self.config.cleanup_predictions:
                discard_fold_outputs(self.env, step, self.config.variants)
            skipped = {"step", "updated", "policy_moved"}
            metrics = {f"train/{key}": value for key, value in result.items() if key not in skipped}
            metrics["train/updated"] = 1.0 if result.get("updated") else 0.0
            metrics["train/policy_moved"] = 1.0 if result["policy_moved"] else 0.0
            metrics["train/step_seconds"] = time.time() - started
            # step is 1-based, as the trainer's own log lines and training_results.json number it
            tm_track.log(metrics, step=int(result["step"]))
            return result

    return TrackedTrainer


def run_grpo(config_path: str, sidecar: dict) -> list:
    """bettermpnn.cli.main's train branch, with the tracking trainer, then the one registered checkpoint."""
    import torch

    from bettermpnn.config import Config
    from bettermpnn.environment import build_environment
    from bettermpnn.mpnn import MPNNModel

    config = Config.from_yaml(config_path)
    if config.steps < 1:
        raise SystemExit(f"steps must be >= 1 (got {config.steps})")
    # GRPO needs at least two variants per step to form a group baseline.
    if config.variants < 2:
        raise SystemExit(f"train mode needs variants >= 2 to compute group-relative advantages (got {config.variants})")
    if config.seed is not None:
        set_seed(config.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[bettermpnn] device: {device}", flush=True)
    mpnn = MPNNModel.load(config.mpnn_weights, device=device)
    env = build_environment(
        config.environment,
        output_dir=config.output_dir,
        target_smiles=config.effective_target_smiles,
        scaffold_name=config.scaffold.name,
        ligand_name=config.ligand.name,
        design_chain_id=config.design_chain_id,
    )
    # The three chain selectors must agree, or RMSD would be scored on a different chain than the one being redesigned.
    if config.chain != config.design_chain_id:
        raise SystemExit(f"chain={config.chain} != design_chain_id={config.design_chain_id}; they must match.")
    env.validate_design_chain(config.chain)

    results = _tracked_trainer()(mpnn, env, config).train()  # raises when no GRPO update was applied (kept from the built-in)
    if not any(r.get("policy_moved") for r in results):
        # The built-in's guard stops at "no update applied". A step whose variants all scored alike applies one that changes nothing, and
        # a run of those ships the starting weights as the trained policy, with train/updates counting every step.
        raise RuntimeError(
            f"GRPO changed the policy in 0 of {len(results)} step(s): every step's scored variants had the same reward, so the group-relative "
            "advantages were zero and the policy still holds its starting weights. No checkpoint was written. Raise the sampling "
            "temperature so the sampled designs differ, or check the per-step rewards for a score that is stuck (for example at 0)."
        )
    _register(results, config.output_dir, sidecar)
    return results


def _register(results: list, output_dir: str, sidecar: dict) -> None:
    """One checkpoint at the end: the final policy, as the built-in ships it.

    Labelled with the last step's numbers. That reward was earned by the policy BEFORE the last update (the trainer samples, scores,
    then updates), so the label describes the weights one update earlier than the ones registered: the same off-by-one the built-in
    has between mpnn_step_N.pt and step N's reward. A per-step checkpoint of the pre-update policy would pair them exactly and let the
    platform pick the best-reward step, but that is a different shipped model (the built-in ships the last policy), so it is not done.
    """
    last = results[-1]
    skipped = {"step", "updated", "time"}
    at_last = {f"train/{key}": value for key, value in last.items() if key not in skipped}
    rewards = [r["mean_reward"] for r in results if "mean_reward" in r]
    summary = {
        "train/first_mean_reward": rewards[0],
        "train/best_mean_reward": max(rewards),
        "train/updates": sum(1 for r in results if r.get("updated")),
    }
    final_path = Path(output_dir) / CHECKPOINT_FILE

    def save(path: Path) -> None:
        shutil.copy2(final_path, path / CHECKPOINT_FILE)
        results_json = Path(output_dir) / "training_results.json"
        if results_json.exists():
            shutil.copy2(results_json, path / "training_results.json")

    tm_track.save_checkpoint(int(last["step"]), at_last, save, sidecar=sidecar)
    tm_track.log_final({**at_last, **summary}, best_step=int(last["step"]))


# --------------------------------------------------------------------------------------------- inputs


def _text(name: str, inputs: dict | None = None) -> str | None:
    """A non-file input: inputs.json first (predictor), then the environment variable of the same name. "None" is unset."""
    value = (inputs or {}).get(name)
    if value is None:
        value = os.environ.get(name)
    if value is None:
        return None
    value = str(value).strip()
    return None if value in ("", "None", "null") else value


def _input_path(name: str, inputs: dict | None = None) -> str:
    value = (inputs or {}).get(name) or os.environ.get(name)
    if isinstance(value, list):
        value = value[0] if value else None
    if value:
        return str(value)
    for folder in (Path("/app/inputs"), Path("inputs")):
        found = sorted(folder.glob(f"{name}.*")) if folder.is_dir() else []
        if found:
            return str(found[0])
    return ""


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _residue_count(path: str) -> int:
    with open(path, errors="replace") as fh:
        return len({line[21:26] for line in fh if line.startswith("ATOM ") and len(line) >= 26})


# --------------------------------------------------------------------------------------------- predictor


@tm.predictor(
    gpu="T4",            # the built-in bettermpnn-inference resources (T4 / 8Gi)
    memory="8Gi",
    inputs=[
        {"name": "inputFile", "type": "pdb", "extension": ["pdb"], "required": True, "displayName": "Scaffold Structure",
         "descr": "The SAME structure the model was trained on (the checkpoint is specific to it). At most 400 residues."},
        {"name": "chain", "type": "text", "default": "A", "required": True, "displayName": "Designed Chain",
         "descr": "The chain to design: the one the model was trained to redesign."},
        {"name": "numSequences", "type": "number", "default": 20, "lowerBound": 1, "upperBound": 1000, "required": False,
         "displayName": "Number of Sequences", "descr": "How many sequences to sample (with replacement; repeats are reported, not dropped)."},
        {"name": "temperature", "type": "number", "default": 0.3, "lowerBound": 0.01, "upperBound": 1.0, "required": False,
         "displayName": "Sampling Temperature", "descr": "Lower is greedier, higher is more diverse."},
        {"name": "seed", "type": "number", "lowerBound": 0, "upperBound": 4294967295, "required": False,
         "displayName": "Random Seed", "descr": "Leave blank for a nondeterministic sample."},
    ],
    # sorted by score, best first; `score` is the model's own mean log-probability over the designed positions (<= 0)
    outputs={"design_id": "string", "sequence": "sequence", "score": "number", "sequence_length": "number", "duplicate_of": "string"},
)
class BettermpnnSampler:
    """Samples sequences from a finished checkpoint, with no structure predictor (the built-in bettermpnn-inference behaviour)."""

    def load(self, artifact_dir):
        import torch

        from bettermpnn.mpnn import MPNNModel

        self.dir = Path(artifact_dir)
        weights = self.dir / CHECKPOINT_FILE
        if not weights.is_file():
            raise job.InputError(
                f"The selected model has no {CHECKPOINT_FILE}. Pick a completed run of this tool."
            )
        sidecar = self.dir / "tamarind_sidecar.json"
        self.trained_on = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mpnn = MPNNModel.load(str(weights), device=self.device)

    def predict(self, inputs):
        from bettermpnn.config import Config

        inputs = dict(inputs or {})
        pdb = _input_path("inputFile", inputs)
        chain = (_text("chain", inputs) or "A").strip()
        try:
            if not pdb or not os.path.exists(pdb):
                raise job.InputError("The input structure was not found. Upload the PDB file the model was trained on.")
            job.check_structure(pdb, chain)
            numbers = {
                "numSequences": _number(_text("numSequences", inputs), 20, 1, 1000, "Number of sequences"),
                "temperature": _number(_text("temperature", inputs), 0.3, 0.01, 1.0, "Sampling temperature", integer=False),
            }
            seed_text = _text("seed", inputs)
            seed = _number(seed_text, None, 0, 4294967295, "Random seed") if seed_text is not None else None
        except job.InputError as exc:
            raise RuntimeError(str(exc)) from exc  # the SDK fails the job with the exception text
        self._warn_if_other_scaffold(pdb, chain)
        if seed is not None:
            set_seed(seed)
        config = Config(
            mode="generate", pdb=pdb, chain=chain, design_chain_id=chain, num_sequences=int(numbers["numSequences"]),
            temperature=float(numbers["temperature"]), seed=seed,
        )
        # The whole structure is in the batch (every chain, not only the designed one), so its positions size the chunks.
        positions = sum(job.mpnn_chain_lengths(pdb).values())
        return job.generate_rows(self.mpnn, config, positions, job.sampling_budget_bytes(self.device))

    def _warn_if_other_scaffold(self, pdb: str, chain: str) -> None:
        """The checkpoint is target-specific. The built-in tool cannot tell; this one stored the scaffold's hash, so it says so."""
        trained = self.trained_on
        if trained.get("chain") and trained["chain"] != chain:
            print(f"[bettermpnn] WARNING: this model was trained to redesign chain {trained['chain']}, not {chain}.", file=sys.stderr, flush=True)
        if trained.get("scaffold_sha256") and trained["scaffold_sha256"] != _sha256(pdb):
            print("[bettermpnn] WARNING: this structure is not the file the model was trained on; sequences are scored by a policy "
                  "that was optimised for another scaffold.", file=sys.stderr, flush=True)


def _number(text, default, low, high, label, integer=True):
    """A number input within its bounds; default when blank."""
    if text is None:
        return default
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise job.InputError(f"{label} must be a number from {low:g} to {high:g}, got {text!r}.") from None
    if not low <= value <= high or (integer and value != int(value)):
        raise job.InputError(f"{label} must be {'a whole number' if integer else 'a number'} from {low:g} to {high:g}, got {text!r}.")
    return int(value) if integer else value


if __name__ == "__main__":
    main()
