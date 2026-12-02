# Vendored, unmodified: Tamarind-Bio/tamarind-tools-bettermpnn @ bettermpnn/environment/protenix.py @ 941fd96b49 (default branch HEAD when audited). MIT, BetterMPNN Authors (fork of Terry-Wang-Lynx/BetterMPNN);
# licence text in bettermpnn/LICENSE.
"""Protenix reward environment.

Protenix is an open AlphaFold3 reproduction. It writes the same artifact SHAPE as
AF3 and reuses most of the same key names, so this is an adapter over
``AlphaFold3Environment`` rather than a second implementation of ``Environment``:
the reward maths, the GRPO coupling, the apo/decoy builders and the sampling-mode
filters are all inherited unchanged.

Three things actually differ, and they are the only things overridden here.

1. The RUNNER. AF3 shells out to a Singularity/Apptainer container; Protenix runs
   from a conda env in the same image.
2. The SUMMARY FILENAME. AF3 writes ``*_summary_confidences.json`` (plural).
   Protenix writes ``*_summary_confidence_sample_<N>.json`` (SINGULAR, plus a
   sample suffix). The scalar keys INSIDE it are the same, so
   ``_parse_summary_file`` is inherited as-is: ``iptm``, ``ptm``, ``has_clash``
   and ``ranking_score`` all carry those exact names.
3. The PAE SOURCE. AF3 puts a pre-reduced ``chain_pair_pae_min`` matrix in the
   summary. Protenix has no such key; it writes the full token-level matrix as
   ``token_pair_pae`` in a sibling ``*_full_data_sample_<N>.json``. So the
   chain-pair reduction the reward needs has to be done here, against a
   token-to-chain map read off the predicted CIF.

The filename and key facts above are grounded in Tamarind's own production
Protenix consumers, which run against real Protenix outputs:
``process_outputs.process_protenix`` (the summary glob and its scalar keys) and
``run_scripts/ipsae.py`` (``token_pair_pae``, and the CIF-derived token map).
"""

import glob
import itertools
import json
import logging
import os
import shlex
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Optional

import numpy as np

from .alphafold3 import AlphaFold3Environment, PAE_MAX, _drop_phantom_seed_entries
from .base import EvalResult

# One token per residue for these, one token per ATOM for anything else (a ligand,
# an ion, a modified residue). Mirrors `residue_set` in ipsae.py.
STANDARD_AA_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    # One token too: Protenix builds UNK for any X, and the target sequence is
    # user-supplied. ipsae.py omits it as well.
    "UNK",
})
NUCLEIC_RESIDUES = frozenset({"DA", "DC", "DT", "DG", "A", "C", "U", "G"})

logger = logging.getLogger(__name__)

# Protenix writes one summary per sample. Both the plain and the seed-nested
# layouts are covered by a recursive walk from the job's output dir.
SUMMARY_GLOB = "*_summary_confidence_sample_*.json"


_LOCAL_INIT_LOCK = threading.Lock()


class _Local(threading.local):
    """Per-worker state for the concurrent path.

    Three things the serial code kept on the instance cannot stay there once a
    step is scored by more than one thread: the summary path a PAE read resolves
    against, the job name an a3m write is keyed on, and the device a subprocess
    is pinned to. Sharing any of them silently crosses variants over, which is
    the failure this whole class exists to make impossible rather than unlikely.
    """

    job_name = None
    summary_path = None
    device = None


class ProtenixEnvironment(AlphaFold3Environment):
    """Score designed sequences with Protenix instead of AlphaFold 3."""

    @property
    def _local(self) -> "_Local":
        """Per-worker state, created on first touch.

        A property rather than an ``__init__`` attribute because this class gets
        built by paths that never run ``__init__`` (a ``__new__`` in a test, an
        unpickle), and a missing attribute there would surface as an
        AttributeError from deep inside a PAE read rather than at construction.
        """
        tl = self.__dict__.get("_local_state")
        if tl is None:
            with _LOCAL_INIT_LOCK:
                tl = self.__dict__.get("_local_state")
                if tl is None:
                    tl = _Local()
                    self.__dict__["_local_state"] = tl
        return tl

    # ---- 0. scoring a step's variants concurrently ---------------------

    def evaluate_batch(self, sequences: list, step: int = 0) -> list:
        """Score a step's variants concurrently, in input order.

        The parent's default is a serial list comprehension that exists to be
        overridden, and not overriding it was the entire source of the serial
        cost: the trainer already hands every variant of a step over in ONE
        call, because they are independent until the gradient update that
        follows them.

        Threads rather than processes: each variant spends essentially all of
        its time waiting on a Protenix subprocess, so the GIL is not the
        constraint and threads keep the MPNN weights in one address space.

        ORDER IS PART OF THE CONTRACT. GRPO computes each variant's advantage
        against the mean of its group, and the trainer zips these results back
        against the sequences it sampled, so a result landing at the wrong index
        trains the policy on another variant's reward. Results are therefore
        placed by index rather than collected in completion order.
        """
        n = len(sequences)
        workers = max(1, int(getattr(self.config, "eval_concurrency", 1) or 1))
        if n <= 1 or workers <= 1:
            return super().evaluate_batch(sequences, step=step)

        workers = min(workers, n)
        gpus = max(1, int(getattr(self.config, "gpu_count", 1) or 1))

        # Fail LOUD when the config asks for more GPUs than the pod actually has.
        # Otherwise every worker past the real count pins CUDA_VISIBLE_DEVICES to a
        # device that does not exist, every Protenix subprocess exits non-zero, and
        # _run_af3 RETURNS FALSE rather than raising, so the unanimous-error guard
        # below (which only inspects `raised`) never fires. The trainer then logs
        # "fewer than 2 successful variants", skips each update, runs every step,
        # and writes a checkpoint identical to the starting weights while reporting
        # success. That is verbatim the outcome this class exists to prevent, and
        # it is the DEFAULT today: the T2 multi-GPU change is not merged, so a
        # config asking for 2+ still lands on a 1-GPU pod.
        if gpus > 1:
            try:
                import torch
                visible = torch.cuda.device_count()
            except Exception:
                visible = None
            # visible == 0 means no CUDA at all (a CPU box, or a test stubbing the
            # runner), where nothing can run regardless and the pod's real GPU count
            # is simply unknowable from here. Only a pod that reports at least one
            # device can contradict the config.
            if visible and gpus > visible:
                raise ValueError(
                    f"gpu_count={gpus} but this pod can see {visible} GPU(s). Workers "
                    f"would pin to devices that do not exist; every variant would fail "
                    f"silently and the run would finish having learned nothing."
                )

        results = [None] * n
        raised: list = []

        # Devices are claimed PER WORKER THREAD, once, and never released for the
        # life of the pool. Assigning per TASK instead looks equivalent and is not:
        # a task's slot is fixed when it is submitted, so as soon as one task
        # finishes early the next task runs on a free thread while carrying a slot
        # that another still-running task is already using, putting two Protenix
        # inferences on one device while another sits idle. A thread claims its
        # device on first touch, so the thread-to-device map is stable and, while
        # workers <= gpus, exclusive.
        claim_lock = threading.Lock()
        next_device = itertools.count()

        def run(index: int, sequence: str):
            if gpus > 1 and self._local.device is None:
                with claim_lock:
                    self._local.device = str(next(next_device) % gpus)
            return self.evaluate(sequence, step, index)

        logger.info(
            "Scoring %d variants of step %d across %d workers on %d GPU(s).",
            n, step, workers, gpus,
        )
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = {pool.submit(run, i, seq): i for i, seq in enumerate(sequences)}
            for future in futures:
                index = futures[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    # One variant failing must not lose the other seven. The
                    # trainer already drops variants whose metrics carry an
                    # error and skips the update when fewer than two survive.
                    logger.error("Variant %d of step %d raised: %s", index, step, exc)
                    raised.append(exc)
                    results[index] = EvalResult(
                        score=0.0, metrics={"error": f"evaluate_raised: {exc}"}
                    )
        except BaseException:
            # Without cancel_futures a KeyboardInterrupt waits out every queued
            # AND running variant, and a running one can sit on Protenix's
            # 3600s timeout.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

        # A deterministic template or config error hits EVERY variant identically,
        # and swallowing it turns a fail-fast into a full-length run that burns the
        # GPU budget and writes a checkpoint identical to the starting weights. The
        # serial path raises these, so this path must too. A real Protenix failure
        # is per-variant and never unanimous, which is what separates the two.
        if raised and len(raised) == n and len({type(e) for e in raised}) == 1:
            raise raised[0]

        # NOT escalated here, and the reasoning is worth keeping because the
        # obvious fix is at the wrong layer. The check above sees only
        # EXCEPTIONS, so a unanimous `_run_af3`-returns-False (missing weights, a
        # non-zero rc, a missing entry point, an out-of-range device slot, the
        # fixed 3600s per-variant timeout) is invisible to it, and the trainer
        # then drops all n, skips every update, and still reports success while
        # saving the STARTING weights. Real hole.
        #
        # Escalating it HERE was tried and is wrong: a unanimous error in ONE
        # batch is not a no-op RUN. A deterministic EXCEPTION recurs identically
        # forever, which is why the check above may abort on it, but a unanimous
        # timeout or rc can be transient load, and aborting the run on one bad
        # step makes the tool less robust rather than more. The property that
        # actually matters, "this run applied zero updates and still reported
        # success", is a RUN-level one the trainer owns and this layer cannot
        # see.

        missing = [i for i, r in enumerate(results) if r is None]
        if missing:
            # Unreachable by construction; asserted rather than trusted, because
            # a None here reaches the trainer as a crash far from its cause.
            raise RuntimeError(f"evaluate_batch produced no result for variants {missing}")
        return results

    # ---- 1. the runner -------------------------------------------------

    def _run_af3(self, json_path: str, output_dir: str, job_name: str) -> bool:
        """Run Protenix in-process (same container, conda env, no Singularity).

        Keeps the parent's name so ``evaluate`` / ``evaluate_all_seeds`` /
        ``evaluate_apo`` / ``evaluate_decoys`` all route here with no further
        overrides. Returns True/False on the same contract as the parent: a
        False here becomes ``EvalResult(score=0.0, error=prediction_failed)``,
        never a fake low score.
        """
        cfg = self.config

        # Free the GPU before handing it to Protenix; MPNN has just sampled.
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        # runner/inference.py, NOT the `protenix pred` click CLI. The two take
        # DIFFERENT flag names for the same things (`--input_json_path` vs
        # `--input`, `--dump_dir` vs `--out_dir`, `--sample_diffusion.N_sample`
        # vs `--sample`), so they are not interchangeable. This mirrors the stock
        # branch of Tamarind's own tool_scripts/run-protenix.sh, including its
        # entry-point fallback: the git-clone layout ships the file at
        # /home/ubuntu/Protenix/, while a wheel install exposes it only as a
        # module.
        shell_cmd = ""
        if getattr(cfg, "protenix_env_script", ""):
            shell_cmd += f"source {shlex.quote(cfg.protenix_env_script)} && "
        shell_cmd += (
            "if [ -f /home/ubuntu/Protenix/runner/inference.py ]; then "
            "  INFER='python3 /home/ubuntu/Protenix/runner/inference.py'; "
            "elif python3 -c 'import runner.inference' >/dev/null 2>&1; then "
            "  INFER='python3 -m runner.inference'; "
            "else echo 'protenix inference entry point not found' >&2; exit 1; fi && "
        )
        shell_cmd += (
            f"$INFER"
            f" --input_json_path {shlex.quote(json_path)}"
            f" --dump_dir {shlex.quote(os.path.abspath(output_dir))}"
            f" --seeds {shlex.quote(self._seed_arg(json_path))}"
            f" --need_atom_confidence True"
            # Kernel selection matches run-protenix.sh's stock branch. Leaving
            # these unset picks the DeepSpeed evo-attention path, which the same
            # wrapper disables by env below.
            f" --triangle_multiplicative torch"
            f" --triangle_attention torch"
        )
        model_name = getattr(cfg, "protenix_model_name", "") or "protenix_base_20250630_v1.0.0"
        shell_cmd += f" --model_name {shlex.quote(model_name)}"
        if getattr(cfg, "protenix_extra_args", ""):
            # Operator escape hatch; already a shell fragment by contract.
            shell_cmd += f" {cfg.protenix_extra_args}"

        logger.info(f"Running Protenix for {job_name}...")
        env = os.environ.copy()
        # Same disable Tamarind's protenix wrapper sets; the DeepSpeed evo-attention
        # kernel is not built in the tool images and its import path is fragile.
        env.setdefault("USE_DEEPSPEED_EVO_ATTTENTION", "false")
        # Pin this worker to its own device on a multi-GPU pod. Unset on the
        # serial path, so the subprocess sees the pod's devices as it always did.
        device = getattr(self._local, "device", None)
        if device is not None:
            # Compose with what the pod already exported rather than overwriting.
            # A runtime that hands us an ABSOLUTE index set (CUDA_VISIBLE_DEVICES=2,3)
            # means our slot i addresses the i-th entry of THAT list, not physical
            # device i, so assigning the bare index can point at a GPU the pod does
            # not own.
            inherited = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if inherited:
                visible = [v for v in inherited.split(",") if v != ""]
                try:
                    env["CUDA_VISIBLE_DEVICES"] = visible[int(device)]
                except (ValueError, IndexError):
                    # More workers than the pod can see: fail loud below rather
                    # than silently sharing or addressing a foreign device.
                    logger.error(
                        f"Protenix: device slot {device} outside inherited "
                        f"CUDA_VISIBLE_DEVICES={inherited!r}; refusing to guess."
                    )
                    return False
            else:
                env["CUDA_VISIBLE_DEVICES"] = device
        try:
            result = subprocess.run(
                ["bash", "-c", shell_cmd],
                capture_output=True, text=True, timeout=3600, env=env,
            )
            if result.returncode != 0:
                logger.error(
                    f"Protenix failed (rc={result.returncode}): {result.stderr[-500:]}"
                )
                return False
            return True
        except subprocess.TimeoutExpired:
            logger.error(f"Protenix timed out for {job_name}")
            return False
        except Exception as e:
            logger.error(f"Protenix error: {e}")
            return False

    @staticmethod
    def _seed_arg(json_path: str) -> str:
        """Mirror the template's modelSeeds onto Protenix's --seeds flag.

        The parent writes seeds into the input JSON as ``modelSeeds``; Protenix
        takes them on the command line instead, so sampling mode's num_seeds
        would silently collapse to one seed without this.
        """
        try:
            with open(json_path) as f:
                data = json.load(f)
            # The file is a Protenix top-level LIST by the time this runs
            # (_wrap_as_protenix_list), and Protenix itself reads modelSeeds off
            # entry 0. Reading it as a dict raises AttributeError, which the except
            # below turns into a silent collapse to ONE seed: sampling mode would
            # quietly lose every seed past the first, with plausible output and
            # nothing to see. Handle both shapes explicitly instead.
            if isinstance(data, list):
                data = data[0] if data else {}
            seeds = data.get("modelSeeds") or [1]
            if isinstance(seeds, int):
                seeds = [seeds]
            return ",".join(str(int(s)) for s in seeds)
        except Exception:
            return "1"

    # ---- 2. the summary filename --------------------------------------

    @staticmethod
    def _find_summary_file(directory: str) -> Optional[str]:
        """The BEST-RANKED sample's summary, matching `_find_structure_path`.

        These two have to agree on which sample they describe. Protenix writes 5
        diffusion samples per seed by default, and taking the lexicographically
        first here while the structure path takes the best-ranked made every
        reward mix iptm/ptm/mean_pae from sample_0 with an RMSD term and an
        emitted structure from a different sample. Every run on disk masks it,
        because they all force `--sample_diffusion.N_sample 1`.

        Selection is by RANK alone, and `_find_structure_path` derives from this
        rather than running its own scan, so the two cannot disagree about which
        sample they describe. The previous asymmetry was that the structure
        selector skipped a candidate whose CIF was missing while this one did
        not, so `evaluate` could take its scalars from one sample and its
        structure from another. Gating THIS on the CIF instead is the wrong half:
        it throws away readable iptm/ptm whenever no sample has a structure, and
        a missing CIF already degrades to a None structure that every caller
        treats as fail-closed.
        """
        best_summary, best_score = None, None
        for summary in sorted(glob.glob(os.path.join(directory, "**", SUMMARY_GLOB),
                                        recursive=True)):
            score = ProtenixEnvironment._ranking_score(summary)
            # Seeded with None rather than -inf. An absent score IS -inf, so a
            # strict comparison against an -inf seed never fires, and when NO
            # sample carries a `ranking_score` this returned None for a
            # directory full of perfectly readable summaries, i.e. parse_failed
            # on every variant of the run. Round 4 removed the fall-back-to-first
            # branch that had been covering it. Keeping `>` also keeps the FIRST
            # candidate among equals, matching `_find_all_seed_outputs`; these
            # selectors disagreeing is what has bitten this module repeatedly.
            if best_score is None or score > best_score:
                best_summary, best_score = summary, score
        return best_summary

    @staticmethod
    def _cif_beside(summary_path: str) -> str:
        """The CIF Protenix writes as a sibling of `summary_path`, same sample."""
        return os.path.join(
            os.path.dirname(summary_path),
            os.path.basename(summary_path)
            .replace("_summary_confidence_", "_")
            .replace(".json", ".cif"),
        )

    def _find_all_seed_outputs(self, output_dir: str) -> list[tuple[int, str, str]]:
        """ONE (index, dir, summary_path) per SEED, for sampling mode.

        Protenix nests per-seed output under a ``seed_<N>`` directory, where AF3
        uses ``seed-<N>_sample-<M>``. Parsing the seed out of the path rather
        than off the filename keeps both layouts working.

        One per SEED, not one per summary. Protenix writes a summary per
        diffusion SAMPLE and `_run_af3` never passes `--sample_diffusion.N_sample`,
        so the shipped default is 5 of them sharing one seed dir. Yielding all of
        them made every caller count samples as seeds, which killed three guards
        at once: `missing = num_seeds - len(seed_results)` went NEGATIVE so the
        failed-seed padding could never fire, the decoy sweep's
        `parsed_seeds < num_seeds` fail-closed became unreachable, and the
        sampler's pass-rate denominator inflated by the sample count. Within a
        seed the best-ranked sample is the one to keep, matching what
        `_find_summary_file` and `_find_structure_path` pick.
        """
        best_per_seed: dict = {}
        for path in sorted(glob.glob(os.path.join(output_dir, "**", SUMMARY_GLOB),
                                     recursive=True)):
            root = os.path.dirname(path)
            seed_idx = self._seed_index_from_path(output_dir, path)
            # Key on the DIRECTORY when no seed component parses, rather than
            # collapsing every such summary onto seed 0. Two different failures
            # otherwise hide here: a layout with no per-seed dir would return one
            # entry for the whole run and fabricate `num_seeds - 1` missing-seed
            # failures, and AF3's top-level ranked summary (which carries no
            # `seed-` component) would collide with the real seed 0.
            key = (0, seed_idx) if seed_idx is not None else (1, root)
            score = self._ranking_score(path)
            prior = best_per_seed.get(key)
            if prior is None or score > prior[0]:
                best_per_seed[key] = (score, root, path)
        return _drop_phantom_seed_entries(best_per_seed)

    @staticmethod
    def _seed_index_from_path(output_dir: str, path: str) -> Optional[int]:
        """The seed index from a `seed_<N>` / `seed-<N>` component, or None.

        Scanned RELATIVE to `output_dir` and from the right. The user's own
        output path is arbitrary, so scanning the absolute path left-to-right
        matches an ancestor first: a run under `/scratch/seed_42/run` took 42 for
        every summary, collapsed every seed onto one key, and then failed every
        decoy closed forever because `parsed_seeds < num_seeds` always held.
        """
        try:
            rel = os.path.relpath(path, output_dir)
        except ValueError:
            rel = path
        for part in reversed(os.path.normpath(rel).split(os.sep)):
            if part.startswith("seed_") or part.startswith("seed-"):
                try:
                    return int(part.split("seed")[1].lstrip("_-").split("_")[0])
                except (IndexError, ValueError):
                    return None
        return None

    @staticmethod
    def _ranking_score(summary_path: str) -> float:
        """`ranking_score`, with ABSENT distinguished from a real 0.0.

        `or` is wrong here in both directions and the three selectors used to
        disagree about which way: a real score of exactly 0.0 is falsy, so
        `or float("-inf")` ranked it below every negative sibling, while
        `or 0.0` promoted an ABSENT score above every negative one. An unranked
        sample must not outrank a ranked one, and a ranked 0.0 must not sink.
        """
        try:
            with open(summary_path) as f:
                raw = json.load(f).get("ranking_score")
        except Exception:
            return float("-inf")
        if raw is None:
            return float("-inf")
        try:
            return float(raw)
        except (TypeError, ValueError):
            return float("-inf")

    def _structure_for_summary(self, seed_dir: str, summary_path: str) -> Optional[str]:
        """The CIF belonging to the SAMPLE that summary describes.

        The parent scans the seed dir, which is right for AF3, where each
        ``seed-<N>_sample-<M>`` dir holds one CIF. Protenix puts every sample of
        a seed in ONE dir, so a directory scan returns sample_0 whatever summary
        was parsed, pairing one sample's RMSD and emitted structure with another
        sample's iptm/ptm.

        Returns None rather than falling back to a directory scan. The scan
        returns sample_0, which silently RESTORES the exact mispairing this
        method exists to prevent, and it would do so with no log line, so an
        upstream naming change would switch the fix off invisibly. Every caller
        already treats a missing CIF as fail-closed, which is both safer and
        louder than a plausible wrong structure.
        """
        cif = self._cif_beside(summary_path)
        if os.path.exists(cif):
            return cif
        logger.warning(
            f"Protenix: no CIF beside {os.path.basename(summary_path)}; refusing to "
            f"substitute another sample's structure."
        )
        return None

    @staticmethod
    def _find_structure_in_dir(directory: str) -> Optional[str]:
        for f in sorted(os.listdir(directory)):
            if f.endswith(".cif"):
                return os.path.join(directory, f)
        return None

    @staticmethod
    def _find_structure_path(directory: str) -> Optional[str]:
        """Pick the CIF paired with the best-ranked sample.

        Protenix names them as siblings, so the pairing is a pure filename
        transform, the same one ``process_protenix`` uses.

        Shares `_find_summary_file`'s selection exactly, so the scalars and the
        structure always describe one sample. No any-CIF fallback: it returned
        sample_0 of the first seed, which is the mispairing this pairing exists
        to prevent, arriving silently when an upstream rename breaks the
        transform.
        """
        best = ProtenixEnvironment._find_summary_file(directory)
        if not best:
            return None
        cif = ProtenixEnvironment._cif_beside(best)
        if not os.path.exists(cif):
            # The sibling `_structure_for_summary` refuses loudly for exactly
            # this; returning a path that does not exist let the trainer's
            # `os.path.exists` guards degrade to silence, so iterative mode
            # stopped advancing the backbone and no best-variant CIF was saved,
            # both with no log line. Round 4 removed the any-CIF fallback that
            # had been guaranteeing an existing path, so this is reachable now.
            logger.warning(
                f"Protenix: best-ranked sample {os.path.basename(best)} has no sibling CIF."
            )
            return None
        return cif

    # ---- 3. the MSA substitution ---------------------------------------

    @contextmanager
    def _job_scope(self, job_name: str):
        """Make ``job_name`` visible to ``_apply_designed_sequence``.

        The parent calls that method from inside each of its three JSON creators
        without passing the name down, so it is stashed here instead.
        Thread-local and cleared in a finally, so a worker cannot inherit
        another's name.

        EVERY creator that reaches ``_apply_designed_sequence`` must wrap itself
        in this. Two of the three did not, and both then wrote the designed
        sequence to the SHARED template a3m. That is harmless while they run
        serially and is the exact crossover the redirect exists to prevent, so
        the invariant is "all creators", not "the one concurrency uses today".
        """
        prior = getattr(self._local, "job_name", None)
        self._local.job_name = job_name
        try:
            yield
        finally:
            # RESTORE, do not clear: clearing would leave a future nested creator
            # call silently writing the SHARED template a3m for the outer scope,
            # which is exactly the crossover this whole mechanism prevents.
            self._local.job_name = prior

    @staticmethod
    def _reject_af3_only_chain_keys(chain: dict, af3_shaped: bool = True) -> None:
        """Refuse the AF3-only chain keys, on EVERY protein chain.

        Inline MSA is rejected on the target as well as the design chain.
        `_apply_designed_sequence` already rejects it for the design chain, and
        its message names THAT chain, so a user starting from the shipped
        af3_template.json (inline on both) fixes chain A, clears that guard and
        ships a target still carrying the inline form. Two independent reviewers
        found this hole from opposite directions.

        Deliberately strict rather than translating: Protenix's msa_featurizer
        does read an inline `unpairedMsa` first and fall back to the Path, but it
        calls that the OLD format, and whether the target silently loses its
        alignment is the difference between a meaningful reward and a run of
        plausible noise. Refusing costs one clear error; guessing wrong costs a
        whole GPU budget with nothing to see.

        An EMPTY templates/modifications list is the normal case and drops
        harmlessly. A POPULATED one does not: Protenix supports both under its
        own schema, unverified against the deployed image, so passing it through
        would silently change what the model is given and dropping it would
        change it just as much while looking like a clean run.
        """
        for inline_key in ("unpairedMsa", "pairedMsa"):
            if chain.get(inline_key):
                raise ValueError(
                    f"Chain carries inline '{inline_key}'. Every protein chain must use "
                    f"'{inline_key}Path' pointing at an a3m file, the TARGET chain "
                    f"included: the target's precomputed alignment is the one expensive "
                    f"artifact in the run, and losing it silently yields plausible "
                    f"rewards computed against a no-MSA fold."
                )
        af3_only_keys = ("templates", "modifications") if af3_shaped else ("templates",)
        for af3_only in af3_only_keys:
            if chain.get(af3_only):
                raise ValueError(
                    f"Design/target chain carries a non-empty '{af3_only}', whose "
                    f"Protenix equivalent is unverified against the deployed image. "
                    f"Translating it blind would silently change the prediction. "
                    f"Confirm the Protenix schema for it before enabling this path."
                )
        # NOT checked here, deliberately: that a path key is PRESENT. A chain with
        # neither the inline keys nor a path does fold without an MSA and does
        # return a plausible reward, which is a real hole a reviewer named. But
        # this function translates SHAPE, and requiring an alignment is MSA
        # POLICY: the design chain's own MSA is single-sequence by design, and
        # `_apply_designed_sequence` already raises when it cannot write one. A
        # blanket requirement here refuses legitimate translation inputs, which
        # is what seven existing tests said when it was tried.

    @staticmethod
    def _to_protenix_entity(entity: dict) -> dict:
        """Translate ONE AF3 sequence entry into Protenix's entity shape.

        Protenix dispatches on the entity KEY and rejects anything it does not
        recognise (`json_parser.add_entity_atom_array`):

            if info := entity_info.get("proteinChain"): ...
            elif ... "dnaSequence" / "rnaSequence" / "ligand" / "ion"
            else: raise ValueError("entity type must be proteinChain, ...")

        AF3 names the same thing `protein`, so an untranslated template dies there.
        Chains are also counted, not named: AF3 carries `id: ["A"]` (or a bare "A"),
        Protenix carries `count: N` and assigns the IDs itself.

        A LIGAND is shaped differently again, and both sides of that are read from
        source rather than assumed. AF3 (and so the parent's `_set_ligand_smiles`)
        writes `{"ligand": {"id": [...], "smiles": S}}`; Protenix documents its own
        form in `build_ligand`'s docstring as a single STRING, either a SMILES or a
        `CCD_`-prefixed code:

            {"ligand": {"ligand": "CCD_ATP", "count": 1}}
            {"ligand": {"ligand": "CCC=O",  "count": 1}}   # smiles

        Anything NOT verified that way still raises. Passing an unknown entity through
        would either be rejected downstream or, worse, misread, and the decoy sweep
        would score designs against the wrong molecule with a plausible number.
        """
        if "proteinChain" in entity:
            # Already Protenix-shaped, but NOT exempt from the refusals: a mixed
            # template would ship its target's inline MSA straight through.
            ProtenixEnvironment._reject_af3_only_chain_keys(
                entity["proteinChain"], af3_shaped=False
            )
            return entity
        if "ion" in entity:
            return entity  # already Protenix-shaped
        if "ligand" in entity and "ligand" in entity.get("ligand", {}):
            lig = entity["ligand"]
            if lig.get("smiles") or lig.get("ccdCodes"):
                # `_set_ligand_smiles` writes an AF3 `smiles` key and reports
                # success, but Protenix folds the `ligand` string regardless.
                raise ValueError(
                    f"Ligand entity is already Protenix-shaped (ligand="
                    f"{lig.get('ligand')!r}) but also carries an AF3 'smiles'/"
                    f"'ccdCodes' override, which Protenix never reads. Put the "
                    f"override in the 'ligand' string itself, or start from an "
                    f"AF3-shaped ligand entity."
                )
            return entity  # already Protenix-shaped ligand (a bare `ligand` string)

        if "protein" in entity:
            chain = dict(entity["protein"])
            ids = chain.pop("id", None)
            ProtenixEnvironment._reject_af3_only_chain_keys(chain)
            for af3_only in ("templates", "modifications"):
                chain.pop(af3_only, None)
            chain["count"] = len(ids) if isinstance(ids, (list, tuple)) else 1
            chain["modifications"] = []
            return {"proteinChain": chain}

        if "ligand" in entity:
            lig = dict(entity["ligand"])
            ids = lig.pop("id", None)
            count = len(ids) if isinstance(ids, (list, tuple)) else 1
            smiles = lig.pop("smiles", None)
            ccd = lig.pop("ccdCodes", None)
            if smiles:
                name = smiles
            elif ccd:
                # Protenix splits a CCD_-prefixed string on "_" for multi-component.
                name = "CCD_" + "_".join(ccd if isinstance(ccd, (list, tuple)) else [ccd])
            else:
                raise ValueError(
                    f"Ligand entity carries neither 'smiles' nor 'ccdCodes': {sorted(entity['ligand'])}"
                )
            return {"ligand": {"ligand": name, "count": count}}

        raise ValueError(
            f"Cannot translate entity {sorted(entity)} to the Protenix schema. "
            "Verified types are protein and ligand; anything else needs its shape "
            "confirmed against the deployed Protenix parser first."
        )

    @classmethod
    def _wrap_as_protenix_list(cls, json_path: str) -> str:
        """Rewrite an AF3-shaped input JSON into the shape Protenix actually accepts.

        Two differences, both fatal and both measured on the box against
        protenix:5.0.0-patched rather than reasoned from docs:

        1. TOP LEVEL. AF3 takes one job as an object; Protenix takes a LIST and
           refuses anything else before the model loads (`runner/inference.py`):
               if not isinstance(json_data, list) or len(json_data) == 0: raise
        2. ENTITY KEY. AF3's `protein` must become Protenix's `proteinChain`, with
           `id` collapsed to `count`. See `_to_protenix_entity`.

        Doing this AFTER the parent writes the file is deliberate: the parent stays
        the single source of truth for the JSON's content, and `_apply_designed_sequence`
        (the per-variant MSA substitution, the load-bearing part) keeps operating on
        the AF3 shape it was written against and needs no change at all.

        The MSA path keys need no translation: `unpairedMsaPath` / `pairedMsaPath` are
        Protenix's own names, confirmed in `protenix/data/msa/msa_featurizer.py`.
        """
        with open(json_path) as f:
            data = json.load(f)
        if isinstance(data, list):
            return json_path  # already translated; each creator wraps, so this repeats
        job = dict(data)
        job["sequences"] = [cls._to_protenix_entity(e) for e in job.get("sequences", [])]
        job.setdefault("covalent_bonds", [])
        with open(json_path, "w") as f:
            json.dump([job], f, indent=2)
        return json_path

    def _create_input_json(self, sequence: str, job_name: str, num_seeds=None) -> str:
        with self._job_scope(job_name):
            return self._wrap_as_protenix_list(
                super()._create_input_json(sequence, job_name, num_seeds=num_seeds)
            )

    def _create_decoy_input_json(
        self, sequence: str, decoy_smiles: str, job_name: str, num_seeds: int = 5
    ) -> str:
        with self._job_scope(job_name):
            return self._wrap_as_protenix_list(
                super()._create_decoy_input_json(
                    sequence, decoy_smiles, job_name, num_seeds=num_seeds
                )
            )

    def _create_apo_input_json(self, sequence: str, job_name: str, num_seeds: int = 1) -> str:
        with self._job_scope(job_name):
            return self._wrap_as_protenix_list(
                super()._create_apo_input_json(sequence, job_name, num_seeds=num_seeds)
            )

    def _apply_designed_sequence(self, data: dict, sequence: str) -> None:
        """Substitute the designed sequence, writing the design chain's a3m to DISK.

        This is the override that matters most, because the per-variant MSA
        mechanism is what makes the whole design loop affordable.

        AF3 carries each chain's MSA INLINE in the input JSON as
        ``unpairedMsa`` / ``pairedMsa`` strings, so the parent rewrites line 2 of
        a string in memory. Protenix instead carries ``unpairedMsaPath`` /
        ``pairedMsaPath`` pointing at per-chain a3m FILES on disk, so rewriting
        the string would be a silent no-op: Protenix would keep reading whatever
        the file held and score every variant against the FIRST sequence, with
        the reward still looking plausible.

        The economics are unchanged and arguably better. The target's rich a3m is
        written once by get_inputs and never touched; the design chain's a3m is
        single-sequence by construction, so a variant costs one small file write
        and still no alignment.
        """
        idx = self.config.design_chain_index
        sequences = data.get("sequences", [])
        if idx >= len(sequences):
            raise ValueError(
                f"design_chain_index={idx} out of range ({len(sequences)} entries)."
            )
        chain = sequences[idx].get("protein")
        if chain is None:
            raise ValueError(
                f"Template entry at design_chain_index={idx} has no 'protein' block."
            )

        old_seq = chain.get("sequence", "")
        if old_seq and len(old_seq) != len(sequence):
            self._warn_once_chain_len(
                f"Designed length {len(sequence)} != template chain length "
                f"{len(old_seq)} at design_chain_index={idx}; check design_chain_index."
            )
        chain["sequence"] = sequence

        # Reject the AF3 inline shape outright rather than silently ignoring it.
        # A template carrying inline MSA here means the input was built for the
        # wrong backend, and the failure mode if we let it through is a whole run
        # of designs scored against a stale sequence.
        for inline_key in ("unpairedMsa", "pairedMsa"):
            if chain.get(inline_key):
                raise ValueError(
                    f"Design chain carries inline '{inline_key}'; the Protenix "
                    f"environment expects '{inline_key}Path' pointing at an a3m "
                    f"file. The input JSON was built for the AlphaFold3 backend."
                )

        # Every variant deep-copies the SAME template, so every variant's design
        # chain names the same a3m path. Writing there would have all of a step's
        # variants overwrite one file and be scored against whichever sequence
        # landed last, with the rewards still in range and nothing to see. So the
        # write is redirected per job and the JSON is repointed at the copy. It is
        # not concurrency-gated: a per-variant file is also what makes a finished
        # run auditable, and it costs one small write that was happening anyway.
        #
        # All three of the parent's JSON creators are wrapped in _job_scope, so a
        # job name is present on every path that reaches here. The fallback below
        # is for a FUTURE caller that forgets to wrap: it preserves the old
        # shared-path behaviour rather than writing nothing, which is the safer of
        # two bad options, but such a caller must not be run concurrently.
        job_name = getattr(self._local, "job_name", None)
        wrote = 0
        for path_key in ("unpairedMsaPath", "pairedMsaPath"):
            a3m_path = chain.get(path_key)
            if not a3m_path:
                continue
            if job_name:
                a3m_path = os.path.abspath(
                    os.path.join(self.input_dir, job_name, f"{path_key}.a3m")
                )
                # Absolute, so it cannot be re-resolved against Protenix's cwd.
                chain[path_key] = a3m_path
            else:
                a3m_path = self._resolve_a3m(a3m_path)
            os.makedirs(os.path.dirname(a3m_path) or ".", exist_ok=True)
            # Single-record by contract, same invariant the parent enforces on
            # the inline form. Overwriting rather than appending is the point.
            with open(a3m_path, "w") as f:
                f.write(f">query\n{sequence}\n")
            wrote += 1

        if not wrote:
            raise ValueError(
                f"Design chain at design_chain_index={idx} has neither "
                f"'unpairedMsaPath' nor 'pairedMsaPath'; nothing to substitute. "
                f"Protenix would score every variant against the template sequence."
            )

    def _resolve_a3m(self, a3m_path: str) -> str:
        """Resolve an a3m path from the input JSON against the run directory.

        Protenix reads these relative to its working directory, so a relative
        path in the template has to be anchored the same way here or the rewrite
        lands somewhere the predictor never reads.
        """
        if os.path.isabs(a3m_path):
            return a3m_path
        base = getattr(self, "input_dir", None) or os.getcwd()
        return os.path.join(base, a3m_path)

    # ---- 4. the PAE source ---------------------------------------------

    def _extract_mean_pae(self, data: dict) -> float:
        """Mean inter-chain PAE between the design chain and every other chain.

        The parent reads ``chain_pair_pae_min`` straight out of the summary dict.
        Protenix has no such key, and the dict handed in here is the SUMMARY, so
        there is nothing in it to reduce. The token-level matrix lives in a
        sibling file, so this resolves that file from the summary path the
        current parse stashed, then reduces it.

        Returns PAE_MAX when the matrix cannot be resolved. That is the parent's
        own degraded value for "no usable PAE" and it drives the PAE reward term
        to zero rather than inventing a favourable number.
        """
        summary_path = getattr(self._local, "summary_path", None)
        if not summary_path:
            logger.error("Protenix PAE: no summary path recorded; scoring PAE as max.")
            return PAE_MAX

        full_data_path = summary_path.replace(
            "_summary_confidence_", "_full_data_"
        )
        cif_path = os.path.join(
            os.path.dirname(summary_path),
            os.path.basename(summary_path)
            .replace("_summary_confidence_", "_")
            .replace(".json", ".cif"),
        )
        if not os.path.exists(full_data_path) or not os.path.exists(cif_path):
            logger.error(
                f"Protenix PAE: missing full_data or CIF beside "
                f"{os.path.basename(summary_path)}; scoring PAE as max."
            )
            return PAE_MAX

        try:
            with open(full_data_path) as f:
                pae = np.asarray(json.load(f)["token_pair_pae"], dtype=float)
        except Exception as e:
            logger.error(f"Protenix PAE: unreadable token_pair_pae ({e}); scoring PAE as max.")
            return PAE_MAX

        parsed = self._parse_cif_tokens(cif_path)
        token_chains = None if parsed is None else parsed[0]
        if token_chains is None or len(token_chains) != pae.shape[0]:
            logger.error(
                f"Protenix PAE: token/chain length mismatch "
                f"({None if token_chains is None else len(token_chains)} vs {pae.shape[0]}); "
                f"scoring PAE as max."
            )
            return PAE_MAX

        polymer_chain_ids = list(dict.fromkeys(token_chains[parsed[1]].tolist()))
        design_chains = self._design_chain_ids(polymer_chain_ids)
        if not design_chains:
            logger.error("Protenix PAE: could not resolve design chain id; scoring PAE as max.")
            return PAE_MAX

        is_design = np.isin(token_chains, design_chains)
        if not is_design.any():
            # Resolution came from the CIF's own chain list, so reaching here is
            # an internal inconsistency rather than a bad template.
            logger.error(
                f"Protenix PAE: resolved design chains {design_chains} match no token; "
                f"scoring PAE as max."
            )
            return PAE_MAX
        if is_design.all():
            # Nothing but the design entity was folded: apo mode, no interface.
            return PAE_MAX

        # Both directions, matching the parent's symmetric treatment.
        vals = np.concatenate([
            pae[np.ix_(is_design, ~is_design)].ravel(),
            pae[np.ix_(~is_design, is_design)].ravel(),
        ])
        return float(vals.mean()) if vals.size else PAE_MAX

    def _parse_summary_file(self, summary_path: str, require_iptm: bool = True):
        """Record the summary path, then defer to the parent.

        The parent's ``_extract_mean_pae`` takes only the parsed dict, which for
        Protenix is not enough to find the PAE, so the path is stashed for the
        override above. Set before the super() call because the parent invokes
        ``_extract_mean_pae`` from inside it.
        """
        self._local.summary_path = summary_path
        return super()._parse_summary_file(summary_path, require_iptm=require_iptm)

    @staticmethod
    def _token_chains_from_cif(cif_path: str) -> Optional[np.ndarray]:
        """One chain id per token, in Protenix's token order.

        A per-RESIDUE walk is wrong the moment a ligand is present, and a ligand
        is the headline use case for this environment. AF3-family tokenization is
        per-residue only for STANDARD polymer residues; a ligand and a modified
        residue each get one token PER ATOM. So a protein+ligand complex produces
        more tokens than residues, the length check against ``token_pair_pae``
        fails, and every variant scores PAE_MAX with a constant reward that looks
        like a well-behaved run.

        The rule below mirrors Tamarind's own production parser,
        ``tamarind-utils/run_scripts/ipsae.py``, which builds exactly this token
        mask off AF3/Protenix CIFs and keys the ligand test on an absent
        ``label_seq_id``. Raw ``atom_site`` columns are read rather than a built
        structure because the ligand marker is the one thing a structure object
        normalises away.
        """
        parsed = ProtenixEnvironment._parse_cif_tokens(cif_path)
        return None if parsed is None else parsed[0]

    @staticmethod
    def _parse_cif_tokens(cif_path: str):
        """(chain id per token, is-polymer per token, auth chain per token).

        Identity is `label_asym_id`, which mmCIF requires to be unique per entity
        instance. `auth_asym_id` is NOT required to be, and conventionally gives a
        bound ligand the same letter as the polymer it sits on, which would fold
        the ligand's tokens into the design chain's mask and score part of the
        interface against itself. Keying on the author column was only ever
        defensible while resolution matched a DECLARED letter; positional
        resolution needs no such match, so the spec-unique column is free.

        `auth` is carried alongside because the RMSD path reads coordinates
        through a parser that matches on the author column, so the two have to be
        joined rather than assumed equal.

        The polymer flag is what makes chain resolution survive two things the
        count alone cannot: apo mode STRIPS ligand entities before writing the
        JSON, and entity order is only assumed, not verified. Polymers are
        neither stripped nor reordered relative to each other, so resolving
        against polymer chains only is stable under both.
        """
        try:
            import biotite.structure.io.pdbx as pdbx
            cat = pdbx.CIFFile.read(cif_path).block["atom_site"]
            comp = cat["label_comp_id"].as_array(str)
            atom = cat["label_atom_id"].as_array(str)
            seq = cat["label_seq_id"].as_array(str)
            chain = cat["label_asym_id"].as_array(str)
            auth_col = cat["auth_asym_id"] if "auth_asym_id" in cat else cat["label_asym_id"]
            auth = auth_col.as_array(str)
            if "pdbx_PDB_model_num" in cat:
                model = cat["pdbx_PDB_model_num"].as_array(str)
                first = model[0] if len(model) else None
                keep = model == first
            else:
                keep = np.ones(len(comp), dtype=bool)
        except Exception as e:
            logger.error(f"Protenix PAE: CIF unreadable ({e}).")
            return None

        chains, comps, auths = [], [], []
        for i in range(len(comp)):
            if not keep[i]:
                continue
            if seq[i] in (".", "?", ""):
                chains.append(chain[i])  # ligand / ion: one token per atom
                comps.append(comp[i])
                auths.append(auth[i])
                continue
            if comp[i] in NUCLEIC_RESIDUES:
                # The input translator refuses nucleic entities, so one here means
                # the CIF did not come from this adapter's own input.
                logger.error(
                    f"Protenix PAE: nucleic residue {comp[i]!r} in {os.path.basename(cif_path)}; "
                    f"this adapter's token model does not cover it."
                )
                return None
            is_rep = atom[i] == "CA" and comp[i] != "CA"
            if is_rep or comp[i] not in STANDARD_AA_RESIDUES:
                # Either the residue's single token, or one of the per-atom
                # tokens a modified residue contributes.
                chains.append(chain[i])
                comps.append(comp[i])
                auths.append(auth[i])
        if not chains:
            return None

        # A chain is POLYMER iff it carries a standard residue. Determined per
        # CHAIN and from the residue NAMES, because neither per-atom marker is
        # trustworthy on the file Protenix actually emits: it writes through
        # biotite's `pdbx.set_structure`, which copies `label_seq_id` from
        # `res_id` for EVERY atom and sets `auth_asym_id = label_asym_id`, so the
        # absent-`label_seq_id` test never fires on a real output and the
        # label-vs-author distinction is inert there. Keying the polymer flag on
        # that marker flagged every ligand atom as polymer, which made
        # `_design_chain_ids` see more polymer chains than the template declares
        # protein entities, refuse, and return PAE_MAX for every variant of the
        # headline protein+ligand case. Residue names survive any writer.
        chains_arr = np.asarray(chains)
        polymer_chains = {c for c, cm in zip(chains, comps) if cm in STANDARD_AA_RESIDUES}
        is_polymer = np.asarray([c in polymer_chains for c in chains], dtype=bool)
        return (chains_arr, is_polymer, np.asarray(auths))

    def _cif_design_chain_id(self, cif_path: str, declared: str) -> str:
        """Resolve the RMSD chain the same way the PAE term resolves its own.

        The parent reads the declared letter, which is right for AF3 and never
        right here: the translator pops `id` in favour of `count`, so the letter
        never reaches Protenix at all. `declared` is pinned by the CLI to the
        chain letter of the user's SCAFFOLD PDB, which bears no relation to the
        letter Protenix assigns at that entity's position, so a scaffold whose
        design chain is B scores RMSD against whatever Protenix called B, i.e.
        the TARGET, for every variant of every step.

        Raising rather than falling back to `declared` is deliberate. Every
        caller of this already treats an RMSD failure as fail-closed, and a
        silent fallback would restore exactly the bug this resolves.
        """
        parsed = self._parse_cif_tokens(cif_path)
        if parsed is None:
            raise ValueError(f"could not read tokens from {os.path.basename(cif_path)}")
        chains, is_polymer, auths = parsed
        design = self._design_chain_ids(list(dict.fromkeys(chains[is_polymer].tolist())))
        if not design:
            raise ValueError("could not resolve the design chain in the predicted CIF")
        # The reference structures are one chain, so a multi-copy design entity
        # scores against its first copy. Hand back the AUTHOR id: resolution runs
        # in label space, and the coordinate parser matches on the author column.
        return str(auths[chains == design[0]][0])

    def _protein_chain_counts(self) -> Optional[list]:
        """Per template entity, how many POLYMER chains Protenix emits for it.

        A non-protein entity contributes 0 rather than being skipped, so the list
        stays index-aligned with ``sequences`` and ``design_chain_index`` keeps
        indexing it directly.
        """
        try:
            counts = []
            for entry in self.template.get("sequences", []):
                if not isinstance(entry, dict) or not entry:
                    return None
                key, inner = next(iter(entry.items()))
                if not isinstance(inner, dict):
                    return None
                if key not in ("protein", "proteinChain"):
                    counts.append(0)
                    continue
                if "count" in inner:
                    counts.append(int(inner["count"]))
                    continue
                ids = inner.get("id")
                counts.append(len(ids) if isinstance(ids, (list, tuple)) else 1)
            return counts
        except Exception as e:
            logger.error(f"Protenix PAE: unreadable template entities ({e}).")
            return None

    def _design_chain_ids(self, ordered_chain_ids: list) -> Optional[list]:
        """Resolve design_chain_index to the chain IDs the CIF actually carries.

        The template DECLARES a chain letter, and that letter never reaches
        Protenix: ``_to_protenix_entity`` pops ``id`` and replaces it with
        ``count``, because Protenix counts chains instead of naming them and
        assigns the letters itself. So matching on the declared letter is only
        ever correct by coincidence, and it coincides exactly when the template
        happens to declare A, B, C in list order, which is what the one real run
        used. Any other template scored a different chain than the config asked
        for, and a letter absent from the CIF scored PAE_MAX for every variant.

        Resolving POSITIONALLY instead is also alphabet-agnostic: the chain IDs
        come from the CIF in order of first appearance, so nothing here has to
        know which letters Protenix hands out or in what sequence.

        An entity with count > 1 owns a BLOCK of chains, and all of them are
        design chains, so the interface being scored is the design ENTITY against
        everything else rather than one copy against its own siblings.

        Resolution is against POLYMER chains only, which is what makes it hold in
        two cases a whole-entity count cannot: apo mode strips ligand entities
        before writing the JSON, so a whole-entity count disagrees with the CIF on
        every apo call of a ligand template; and the entity ORDER Protenix emits
        is assumed rather than verified, where a parser that groups polymers ahead
        of non-polymers would keep the totals equal while moving the design chain.
        Neither can move a polymer past another polymer.

        What remains UNVERIFIED, and what the box run with a ligand settles, is
        that Protenix emits POLYMER chains in input order. The length guard keeps
        a violation of that loud instead of silently off by one chain.
        """
        counts = self._protein_chain_counts()
        if not counts or sum(counts) == 0:
            logger.error("Protenix PAE: template declares no protein entities.")
            return None
        if sum(counts) != len(ordered_chain_ids):
            logger.error(
                f"Protenix PAE: template expands to {sum(counts)} protein chains but the "
                f"CIF carries {len(ordered_chain_ids)} polymer chains ({ordered_chain_ids}); "
                f"refusing to guess which is the design chain."
            )
            return None
        idx = self.config.design_chain_index
        if not 0 <= idx < len(counts):
            logger.error(
                f"Protenix PAE: design_chain_index={idx} out of range ({len(counts)} entities)."
            )
            return None
        if counts[idx] == 0:
            logger.error(
                f"Protenix PAE: entity at design_chain_index={idx} is not a protein chain."
            )
            return None
        start = sum(counts[:idx])
        return ordered_chain_ids[start:start + counts[idx]]
