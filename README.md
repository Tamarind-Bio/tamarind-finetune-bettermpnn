# BetterMPNN RL sequence optimization, finetuning tool

**Status: partial. The training loop, the reporting and the predictor are ported and tested on CPU against a stubbed reward. The
image is written from public sources but has NEVER been built or run, and the Protenix reward has never run here.** Read
"Not built or run" before relying on anything below.

Finetune ProteinMPNN with GRPO (group-relative policy optimisation) against a Protenix co-folding reward for one scaffold complex
and one designed chain, watch the reward curves live, compare runs in Experiments, and sample sequences from the trained policy.
Open source; fork it to change the training.

It is a port of Tamarind's built-in **BetterMPNN RL Sequence Optimization** tool (`bettermpnn-finetune`) and of its inference tool
(`bettermpnn-inference`).

## What it trains

You give a PDB with the chain to redesign and its target (at most 400 residues, numbering gaps counted), the designed chain's ID, optionally a ligand SMILES
and the target chains' sequences. Each step samples 8 sequences for the designed chain from the current ProteinMPNN policy, folds each
with the target (and ligand) using Protenix, turns the structure confidences into a reward (iptm 0.55, ptm 0.05, PAE 0.4, clash
penalty 0.1), and applies one GRPO update with a KL penalty to the frozen starting policy. The result is a ProteinMPNN checkpoint that
prefers sequences scoring well against **this** scaffold: it means nothing for another structure.

Fixed as in the built-in tool: group size 8, learning rate 1e-4, beta 0.01, gradient clip 1.0, reward shaping alpha 0.7, advantage
scale 5.0, reward weights as above, the whole designed chain redesigned (no residue subset), and the starting weights
(`v_48_020`, ProteinMPNN's published vanilla model).

## Settings

Hyperparameters (names, defaults and bounds as in the built-in form):

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `steps` | int, 1 to 40 | 40 | GRPO steps. 40 steps take about 7.6 h on one L40S (each co-fold about 85 s, 100 s with a ligand, 8 per step, serial), up to about 13 h in the worst case. The timeout is 16 h. |
| `temperature` | float, 0.01 to 1.0 | 0.3 | ProteinMPNN sampling temperature while training. |
| `seed` | int, 0 to 4294967295 | none | Blank is a nondeterministic run. With a seed the sampling is reproducible; the Protenix reward may still vary. |

Inputs (not hyperparameters): `inputFile` (the PDB), `chain` (default `A`), `ligandSmiles` (optional), `targetSequence` (optional,
see below).

**Target Sequence(s).** The built-in tool computes a multiple-sequence alignment for each target chain (the website derives the
sequences from the structure). Here you give them: every chain except the designed one, in colon-separated one-letter sequences. The
input is flagged `usesMsa`, so Tamarind aligns them and stages `/app/inputs/msas/<n>.a3m`; each alignment is matched to its chain by
its own query sequence (not by file number). Chains with no matching alignment are folded from a single sequence and the log says so:
the built-in tool measured a target chain pTM of about 0.26 in that case, so absolute rewards are unreliable. A structure with only the
designed chain needs no target sequence.

## What it reports

Live, one point per GRPO step (step = the trainer's own 1-based step number): `train/mean_reward`, `train/max_reward`,
`train/min_reward`, `train/n_failed`, `train/loss`, `train/kl` (KL from the **starting** ProteinMPNN, not from the previous step),
`train/policy_loss`, the per-step means of every per-variant metric the reward reports (`train/iptm`, `train/ptm`, `train/mean_pae`,
`train/has_clash`, `train/ranking_score`), `train/updated` (1 when a GRPO update was applied), `train/step_seconds`.

**Objective: `train/mean_reward`, max. There is no held-out data: this is a single scaffold optimised against its own reward, so runs
are ranked on a training signal (a mean over 8 designs per step, which is noisy).** Failed folds are excluded from the group baseline
and counted in `train/n_failed`. A run in which no step had two successful folds raises instead of shipping the starting weights.

**Checkpoint:** one, at the end of training, holding `mpnn_final.pt` (the policy after the last update, the file the built-in tool
ships), `training_results.json` and `tamarind_sidecar.json` (the designed chain, the scaffold's sha256 and residue count, the designed
chain's length, the hyperparameters). It is labelled with the last step's numbers. That reward was earned by the policy one update
earlier than the registered weights (the trainer samples, scores, then updates), the same off-by-one the built-in tool has between
`mpnn_step_N.pt` and step N's reward. A per-step checkpoint of the pre-update policy would pair them exactly and let the platform
pick the best-reward step, but that would ship a different model than the built-in does, so it is not done. Final summary lines:
`train/first_mean_reward`, `train/best_mean_reward`, `train/updates`.

The trainer also writes `variant_log.csv` (every design of every step with its metrics), `training_results.json`, training-curve
plots, the best structures of each step and `mpnn_step_N.pt` every 10 steps into the run's output folder (these are not registered).

## Serving the model

`@tm.predictor` (`BettermpnnSampler`): samples sequences from a finished checkpoint with no structure predictor, as the built-in
`bettermpnn-inference` does (its `generate` mode).

- Inputs: `inputFile` (the SAME scaffold PDB), `chain`, `numSequences` (default 20, 1 to 1000), `temperature` (default 0.3), `seed`.
- Output `predictions.csv`: `design_id`, `sequence`, `score` (the policy's own mean log-probability over the designed positions, at
  most 0, higher is better), `sequence_length`, `duplicate_of`; sorted by score, best first. Sampling is with replacement; repeats are
  reported, not dropped.
- A request that fits one batch is sampled in one batch, exactly as the built-in tool does it. One batch of `numSequences` sequences over a
  scaffold of up to 400 positions needs about 0.8 MB per sequence-position (measured on CPU), hundreds of GB at the form's maximum, so a
  request that would not fit the card (75% of its memory) is sampled in consecutive chunks of whatever size does (about 35 on a T4 at 400
  positions, so about 29 chunks for 1000 sequences; that figure was computed from the measurement, not run on a GPU). The chunks draw from the seeded random stream one after the other, so a chunked request is
  reproducible with a seed but is not the sample one huge batch would have drawn; design ids and `duplicate_of` run across the chunks.
- The built-in tool cannot tell whether you supplied the scaffold the model was trained on. This one stored the scaffold's sha256 and
  the chain, and prints a warning to the job log when either differs (it does not refuse: the built-in does not).
- Models trained by this tool only. The built-in tool has no base-model mode for this one (a model is required).
- No `task` is declared (a generator needs a lead-tagged column, which the decorator cannot express), so the platform will warn that
  there is no task type.

## Differences from the built-in Tamarind tool

- **Checkpoint:** one registered checkpoint, at the end (the built-in registers `mpnn_final.pt` as well); see above.
- **Size cap:** the 400-residue cap also counts the positions ProteinMPNN reads, because it walks every residue number from a chain's
  lowest to its highest and fills each number the file skips (and each insertion code) with a placeholder, and the designed chain's
  sample, placeholders included, is the sequence Protenix folds. A chain numbered 1 and 9999 is 9999 positions to it, not two. The
  built-in counted atom records only, so a structure of at most 400 residues whose gaps push ProteinMPNN's count past 400 ran there
  and is refused here, with the per-chain counts in the message. A designed chain whose id is not a letter or a digit is refused too
  (ProteinMPNN never reads it). A residue number the parser cannot read is refused instead of crashing mid-run.
- **Large predictor requests are chunked** (above): the built-in sampled `numSequences` in one batch whatever the scaffold size, which
  cannot fit a T4 for a large request; requests that fit are unchanged.
- **A run that never changes the policy fails.** The built-in's trainer fails a run in which no GRPO update was applied, but counts a step
  as updated whenever the optimizer ran. When every scored variant of a step has the same reward (a stuck score, or a temperature so low
  that the eight designs are identical) the advantages are zero and, while the policy equals the reference, so is the KL term: the step
  changes no weight, and a run of such steps registered the starting weights as the trained policy. Each step now logs `train/policy_moved`
  (1 when any weight changed), and a run in which none did fails with a message and registers nothing.
- **Selenocysteine and pyrrolysine in a target chain are refused.** The built-in turned them into `U` and `O` and sent them to Protenix,
  whose input parser has no letter for either (it looks the 20 standard letters and `X` up directly), so every fold of that job failed
  and the job ran every step before reporting zero updates. Here the job is refused up front, naming the chain and the residue; replace
  them with cysteine or lysine in the file. A `SEC` in the designed chain is unaffected (its template sequence is replaced by ProteinMPNN's sample at every fold).
- **Ligand chain id.** The ligand takes the built-in's first free id of `LXYZWVU0123456789`; a structure that uses all seventeen of those (the
  built-in raised a bare `StopIteration`) gives it the first free other letter or digit, and one that uses every one-character id is refused
  with a message.
- **Fold outputs are deleted after each step.** The vendored trainer honours `cleanup_predictions` (on by default) for the decoy folds only, so
  the built-in left every target fold's Protenix input and prediction on disk. Here each step's `af3_inputs/step_<s>_variant_<i>` and
  `af3_predictions/step_<s>_variant_<i>` are removed once the step has been scored and its best variant's structure copied into
  `step<N>_best_var<i>/bound_target.cif` (a full-data JSON per sample is about 10 MB for a 410-token complex, times five samples, 320 folds).
  What is kept: the best structure of each step, `metrics`/`training_results.json`, `mpnn_step_N.pt`.
- **Per-step reporting:** `tm.log` from a one-method subclass of the vendored trainer (`_train_step`); the training loop is unmodified.
- **Target alignments** come from the platform's `usesMsa` staging (`/app/inputs/msas/<n>.a3m`) and a `targetSequence` input, not from
  a field the website stamps from the uploaded structure.
- **Protenix weights and reference data and ProteinMPNN's starting weights are baked into the image** (public sources, below), not staged
  at job start from a shared drive or a private bucket.
- **Image:** public base and public sources; the built-in image is `FROM` a private registry image whose "patched" delta is unknown here.
- The non-Premium cap of 11 steps does not exist for a custom tool. `bettermpnn.cli` and its AlphaFold 3 sampling mode are not carried
  over (only training and `generate`); `generate` is vendored from an open, unmerged PR of the image repository (see Upstream).

## Inherited behaviour worth knowing

The Protenix reward environment (`bettermpnn/environment/`) is the built-in tool's, vendored byte for byte (blob hashes equal to the
image repository's at `941fd96b49`); the port does not change what it rewards. Three properties follow. The PAE term is the mean over every
design-to-other-chain token pair (Protenix writes no per-chain-pair minimum, so the AF3 environment's reduction does not apply), so a
longer partner weighs more than a shorter one. The Protenix command line does not set `--sample_diffusion.N_sample`, so each fold draws Protenix's
default of five diffusion samples per seed (`configs/configs_base.py:182` at v2.0.0) and the reward reads the best-ranked of them (`_find_summary_file`);
the built-in's command is the same file (what the private "-patched" Protenix image sets as its default is not known here), and the form's 85 s per fold is its figure.
And a Protenix run that exits 0 without writing a prediction is only discovered when its
summary is parsed: that variant is dropped with a logged warning, a step in which fewer than two variants score skips its update, the run
goes on through every step, and it ends with an error only if no step applied an update (nothing is registered then).

## Not built or run (what is BLOCKED-ON, with evidence)

Nothing here was run against Protenix, on a GPU, or in Docker. What was run: the vendored GRPO loop and the predictor on CPU with the
real ProteinMPNN weights and a **stub reward** (`tests/stub_env.py`), and the platform's own config parsers over `config.json` and the
decorators. The pieces the built-in tool takes from private places, and what stands in for each here:

| Needed | Where the built-in tool takes it (private) | Public equivalent used here | What is NOT known |
|---|---|---|---|
| Base image | `FROM <private prod registry>/protenix:5.0.0-patched` (image repo `Dockerfile:14`) | Protenix tag `v2.0.0` = commit `2475421477ab414b571149ad4a875c390ff8a35d` (Apache-2.0), the commit the platform's protenix image is documented to be built from (its Dockerfile header); `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`; torch 2.7.1+cu128 | What "-patched" changes over the plain 5.0.0 build; the platform image's frozen transitive pins (`constraints.txt`). A reward computed here may differ from the built-in tool's. |
| ProteinMPNN starting weights | `s3://<private bucket>/bettermpnn/weights/vanilla/v_48_020.pt` (`Dockerfile:82`), described there as a mirror of the published file | `dauparas/ProteinMPNN` `vanilla_model_weights/v_48_020.pt` at commit `8907e667`, 6,681,301 bytes, sha256 `c9cb4a67...f5bd` (MIT) | That the private copy is byte-identical (not checkable from here). |
| Protenix weights | staged at job start from a shared drive or a private bucket with injected credentials (`run_bettermpnn.py:80-114`) | `https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_base_20250630_v1.0.0.pt`, 1,475,945,945 bytes (URL from Protenix's `web_service/dependency_url.py`); weights licence Apache-2.0 (Protenix README, "code and model parameters") | No sha256 (1.4 GB, not downloaded here); only the size is asserted at build. |
| Protenix reference data | same staging: `common/components.cif`, `search_database/pdb_seqres_2022_09_28.fasta` | `common.tar.gz` (475,085,654 B) and the single file `search_database/pdb_seqres_2022_09_28.fasta` (232,899,463 B); the full `search_database.tar.gz` is 30.7 GB and is not fetched | Whether Protenix's inference reads `pdb_seqres` when no templates are used (kept because the built-in stages it); whether the `common` tarball holds everything the built-in's `common/` prefix did. |
| Target MSAs | the platform's MSA worker, staged by index | the `usesMsa` opt-in (`targetSequence` input) | Whether it delivers alignments for this tool end to end: unproven. |
| `generate` mode of the predictor | open PR #2 of the image repository (`f60cfc4956`); the default branch has no `generate` | vendored from that PR | How the live image got `generate` mode (the repository has no deploy workflow): unknown. |

Everything in the Dockerfile is therefore a plan to verify. First things to check on a GPU box: `docker build`; that
`runner/inference.py` at that Protenix commit accepts the flags `bettermpnn/environment/protenix.py` passes (`--input_json_path`,
`--dump_dir`, `--seeds`, `--need_atom_confidence`, `--triangle_multiplicative torch`, `--triangle_attention torch`, `--model_name`);
one real co-fold with `PROTENIX_ROOT_DIR=/opt/protenix_data`; that a run with no network gets as far as the first fold; reward parity
against the built-in tool on one scaffold.

## Upstream and licences

Upstream code: [BetterMPNN](https://github.com/Terry-Wang-Lynx/BetterMPNN) (MIT, BetterMPNN Authors) as forked by Tamarind
(`bettermpnn/`, vendored unmodified from the image repository at `941fd96b49`, plus `config.py` and `generate.py` from open PR #2 at
`f60cfc4956`; the file headers say which; licence text in `bettermpnn/LICENSE`), including ProteinMPNN's code
([dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN), MIT). Protenix: Apache-2.0 (code and weights), installed from the
pinned commit. Weights: ProteinMPNN v_48_020 (MIT repository), Protenix `protenix_base_20250630_v1.0.0` (Apache-2.0). `bettermpnn_job.py`
is ported from Tamarind's `tamarind-utils` at commit `902329d6f` (`run_scripts/run_bettermpnn.py`, `get_inputs.py`), headers name it.

## Develop locally (CPU, no Docker, no Protenix)

```bash
# contract and input tests only (what CI runs)
uv run --python 3.12 --with pytest --with pyyaml \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
  pytest tests -q
# the GRPO loop and the predictor with the stub reward (downloads ProteinMPNN's 6.7 MB weights once, checks the sha256)
uv run --python 3.12 --with pytest --with torch --with numpy --with pyyaml --with matplotlib --with biotite \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
  pytest tests -q
```

`tests/` build their structure in code; no data file is committed. `tm_track.py` and `dev/check_conformance.py` are shared across the
Tamarind finetuning repos and identical in each.
