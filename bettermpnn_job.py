"""Job preparation for BetterMPNN RL sequence optimization: structure checks, the Protenix input template, the run config.

PORTED from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8 (Tamarind's own code):
  run_scripts/run_bettermpnn.py   chain_sequences, write_single_sequence_a3m, _a3m_query_sequence, staged_target_alignments,
                                  build_template, common_config, build_finetune_config, build_inference_config
  get_inputs.py                   _bettermpnn_inputs (the structure checks the built-in tool runs at submit)
What changed, and why (each is listed again in the README):
  * paths are arguments (the built-in used the job's home folder under /home/ubuntu);
  * target alignments come from /app/inputs/msas/<n>.a3m (what the platform stages for a custom tool whose sequence input has
    `usesMsa`), not from the built-in's <job>/target_msa; they are still matched to chains by their own query line;
  * the Protenix weights and reference data are read from PROTENIX_DATA_DIR, which the image bakes (the built-in staged them at job
    start from a shared drive or a private bucket);
  * the ProteinMPNN starting weights are read from MPNN_WEIGHTS (baked), not /home/ubuntu/weights;
  * errors are InputError, not the built-in's exit-2 marker;
  * the structure-size cap also counts the positions ProteinMPNN's parser reads (numbering gaps and insertion codes included), see
    mpnn_chain_lengths: the built-in counted atom records only, so a chain numbered 1 and 9999 passed as two residues.
"""

import glob
import json
import os
from pathlib import Path

import yaml

# Where the image bakes the policy's starting weights and Protenix's weights and data (see the Dockerfile). Environment
# overrides exist so a laptop or a test can point elsewhere; the defaults are what the image holds.
MPNN_WEIGHTS = os.environ.get("BETTERMPNN_MPNN_WEIGHTS", "/opt/bettermpnn/weights/vanilla/v_48_020.pt")
PROTENIX_DATA_DIR = os.environ.get("BETTERMPNN_PROTENIX_DATA", "/opt/protenix_data")
# Where the platform stages the per-chain alignments of a custom tool whose sequence input has `usesMsa`: <n>.a3m, 1-indexed.
PLATFORM_MSA_DIR = "/app/inputs/msas"

MAX_RESIDUES = 400  # get_inputs.BETTERMPNN_MAX_RESIDUES

# The sentinels run_bettermpnn.stage_protenix_data checks: each prefix must hold its file or staging fails there, not later.
PROTENIX_SENTINELS = (
    ("checkpoint", "protenix_base_20250630_v1.0.0.pt"),
    ("common", "components.cif"),
    ("search_database", "pdb_seqres_2022_09_28.fasta"),
)

# A literal table, not a library lookup: residue tables differ by library version.
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Common modified residues that PDB files carry in ATOM records, mapped to their parent so
    # a structure containing one does not silently lose a position and shift the whole chain.
    "MSE": "M", "SEC": "U", "PYL": "O", "HSD": "H", "HSE": "H", "HSP": "H",
}


# The chain ids ProteinMPNN's parse_PDB tries (init_alphabet plus str(0..299); only the one-character ones can match a PDB column).
MPNN_CHAIN_IDS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")


class InputError(Exception):
    """A problem with the customer's structure or settings; the message is meant for them."""


def mpnn_chain_lengths(pdb_path) -> dict:
    """{chain_id: number of positions ProteinMPNN builds for that chain}, counted the way its parser counts them.

    A pure-text mirror of bettermpnn/mpnn/protein_mpnn_utils.py parse_PDB_biounits (this module is imported without torch, so it
    cannot call the parser; tests/test_smoke.py compares the two on fixtures). The parser walks every residue NUMBER from the
    chain's lowest to its highest and inserts a placeholder (X, NaN coordinates) for each number the file skips, and one position
    per insertion code, so a chain with residues 1 and 9999 is featurized as 9999 positions. ATOM records and HETATM MSE count;
    every other HETATM is ignored; chain ids outside MPNN_CHAIN_IDS are never read. Raises InputError for a residue number the
    parser cannot read (it would crash there, mid-run).
    """
    numbers = {}  # chain id -> {residue number: set of insertion codes}
    with open(pdb_path, "rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", "ignore").rstrip()
            if line[:6] == "HETATM" and line[17:20] == "MSE":
                line = "ATOM  " + line[6:]
            if line[:4] != "ATOM" or line[21:22] not in MPNN_CHAIN_IDS:
                continue
            text = line[22:27].strip()
            try:
                number, icode = (int(text[:-1]), text[-1]) if text[-1].isalpha() else (int(text), "")
            except (ValueError, IndexError):
                raise InputError(
                    f"Chain {line[21]} has a residue number this tool cannot read ({text!r} in columns 23-27 of the line "
                    f"'{line.strip()[:40]}'). Residue numbers must be whole numbers, optionally followed by an insertion-code letter."
                ) from None
            numbers.setdefault(line[21], {}).setdefault(number, set()).add(icode)
    return {
        cid: (max(nums) - min(nums) + 1) + sum(len(codes) - 1 for codes in nums.values())
        for cid, nums in numbers.items()
    }


def check_protenix_data(root: str = PROTENIX_DATA_DIR) -> str:
    """The Protenix root dir, after checking every sentinel exists (run_bettermpnn.stage_protenix_data's check)."""
    missing = [f"{prefix}/{name}" for prefix, name in PROTENIX_SENTINELS if not os.path.isfile(os.path.join(root, prefix, name))]
    if missing:
        raise RuntimeError(
            f"Protenix data not found under {root}: missing {', '.join(missing)}. The image bakes these at build time "
            "(see the Dockerfile and the README's 'Not built or run' section); the runtime has no network."
        )
    os.environ["PROTENIX_ROOT_DIR"] = root
    return root


def check_structure(pdb_path: str, chain: str) -> None:
    """get_inputs._bettermpnn_inputs: the checks the built-in tool runs on the uploaded structure.

    The chain check is not cosmetic. ProteinMPNN featurizes the named chain, and a chain that is not in the file yields an
    empty design mask, which scores every variant identically. GRPO computes advantages WITHIN a group, so a reward term that
    is equally wrong for every member contributes nothing and the run completes looking normal.
    Parsed as text, not through biopython: a chain-id read must not depend on a residue table that differs by library version.
    """
    design_chains, residues, has_atoms = set(), set(), False
    with open(pdb_path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("ATOM  ") and len(line) > 21:
                has_atoms = True
            # Designable chains need a CA in an ATOM record, else the design mask is empty.
            if (
                line.startswith("ATOM  ")
                and len(line) >= 27
                and line[12:16].strip() == "CA"
                and line[16:17] in (" ", "A")
                and line[21].strip()
            ):
                design_chains.add(line[21])
            # Size-cap tally, keyed as the website's updatePdbResidueCount (ATOM only, chain + resSeq).
            if line.startswith("ATOM ") and len(line) >= 26:
                residues.add(line[21:26])
    if not has_atoms:
        raise InputError("The uploaded structure has no ATOM records. Upload a PDB file containing the designed chain and its target.")
    if chain not in design_chains:
        raise InputError(
            f"Chain '{chain}' is not a protein chain in the uploaded structure. Chains that can be redesigned: "
            f"{', '.join(sorted(design_chains)) or 'none'}. A chain made only of ligand or water records has no residues to design."
        )
    if len(residues) > MAX_RESIDUES:
        raise InputError(
            f"The uploaded structure has {len(residues)} residues, which exceeds the maximum of {MAX_RESIDUES}. Every "
            "optimization step cofolds the complex several times, so a larger structure makes the run time grow past the point "
            "where it can finish. Trim the structure to the designed chain and its target."
        )
    # The count above is atom records. ProteinMPNN is handed every residue NUMBER from each chain's lowest to its highest, and the
    # designed chain's sample (placeholder X for each skipped number) is what Protenix folds, so the size that matters is this one.
    lengths = mpnn_chain_lengths(pdb_path)
    if chain not in lengths:
        raise InputError(
            f"Chain '{chain}' cannot be redesigned: ProteinMPNN reads chain ids made of a letter or a digit (A-Z, a-z, 0-9) only. "
            "Rename the chain and resubmit."
        )
    positions = sum(lengths.values())
    if positions > MAX_RESIDUES:
        raise InputError(
            f"ProteinMPNN reads {positions} positions in the uploaded structure, which exceeds the maximum of {MAX_RESIDUES}: it "
            f"counts every residue number from each chain's first to its last, so numbering gaps count (the file has "
            f"{len(residues)} residues). Positions per chain: {', '.join(f'{c} {n}' for c, n in sorted(lengths.items()))}. "
            "Renumber the chains consecutively, or trim the structure to the designed chain and its target."
        )


def chain_sequences(pdb_path, skipped=None):
    """Ordered {chain_id: one-letter sequence} for every protein chain, from CA atoms.

    CA atoms define the residue order ProteinMPNN sees and the sequence Protenix is given, so reading them is what keeps the two
    halves describing the same molecule. altLoc is filtered to the primary conformer. `skipped`: pass a dict to receive
    {chain_id: [residue names this table does not know]}; those residues are DROPPED, which shortens the sequence against the
    backbone ProteinMPNN featurizes, so the caller has to decide what that means per chain.
    """
    chains, seen = {}, set()
    with open(pdb_path, "r", errors="replace") as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 27:
                continue
            if line[12:16].strip() != "CA" or line[16:17] not in (" ", "A"):
                continue
            res = line[17:20].strip().upper()
            # HETATM is read only for a residue this table knows: MSE is a HETATM that belongs to the chain.
            cid = line[21]
            key = (cid, line[22:27])  # resSeq + insertion code
            if key in seen:
                continue
            if res not in AA3_TO_1:
                if skipped is not None:
                    skipped.setdefault(cid, []).append(res)
                seen.add(key)
                continue
            seen.add(key)
            chains.setdefault(cid, []).append(AA3_TO_1[res])
    return {c: "".join(s) for c, s in chains.items()}


def write_single_sequence_a3m(path, sequence):
    """One query record. The DESIGN chain must be single-sequence (the tool rewrites line 2 every step)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f">query\n{sequence}\n")
    return path


def _a3m_query_sequence(path):
    """The gapless uppercased query sequence of a ColabFold a3m, or None.

    LINE-SCANNED, not two readlines: a real ColabFold a3m opens with a `#<len>\\t<count>` cardinality line and names its query
    `>101`, so a parse that requires line 1 to be a `>` header discards every real alignment. Sequence lines are accumulated
    until the next record, so a wrapped query is not truncated.
    """
    try:
        with open(path, "r", errors="replace") as fh:
            parts = []
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(">"):
                    if parts:
                        break  # the query record ended at the next header
                    continue
                parts.append(line)
    except OSError as e:
        print(f"could not read staged alignment {path}: {e}", flush=True)
        return None
    # Strip a3m insertion case and gaps so the comparison fails only on a real disagreement.
    return "".join(parts).upper().replace("-", "") or None


def staged_target_alignments(msa_dir=PLATFORM_MSA_DIR):
    """Map {query sequence -> a3m path} for the alignments the platform staged.

    Keyed on each a3m's OWN query line, never on its filename index: the index is the MSA worker's record order and the chain order
    here is a second parse of the structure; trusting the index would turn a disagreement into chain B silently carrying chain C's
    alignment, which GRPO cannot see (the reward is wrong the same way for every variant). Matching on content makes a disagreement
    degrade to the single-sequence fallback plus a warning. A chain whose sequence appears twice maps to one alignment.
    """
    found = {}
    if not os.path.isdir(msa_dir):
        return found
    for path in sorted(glob.glob(os.path.join(msa_dir, "*.a3m"))):
        query = _a3m_query_sequence(path)
        if not query:
            print(f"staged alignment {path} has no readable query record, ignoring it", flush=True)
            continue
        found.setdefault(query, path)
    return found


# The ligand's chain id: the built-in's preferred letters first, in its order (run_bettermpnn.py: next(c for c in "LXYZWVU0123456789"
# if c not in used), which raised a bare StopIteration once a structure used all seventeen), then every other id ProteinMPNN reads.
LIGAND_CHAIN_IDS = "LXYZWVU0123456789" + "".join(sorted(MPNN_CHAIN_IDS - set("LXYZWVU0123456789")))


# One-letter codes this module gives to residues Protenix's input format has no letter for: Protenix maps a protein sequence through a direct
# lookup of the 20 standard letters plus X (protenix/data/inference/json_parser.py PROTEIN_1to3, v2.0.0), so a U or an O raises KeyError in
# its data loader and every fold of the run fails.
PROTENIX_UNSUPPORTED = {"U": "selenocysteine (SEC)", "O": "pyrrolysine (PYL)"}


def ligand_chain_id(used) -> str:
    """The first chain id of LIGAND_CHAIN_IDS that no protein chain of the structure uses; a structure that uses every one is refused."""
    free = next((c for c in LIGAND_CHAIN_IDS if c not in used), None)
    if free is None:
        raise InputError(
            f"The structure uses every one-character chain id ({len(LIGAND_CHAIN_IDS)} of them), so there is none left to give the "
            "ligand. Remove chains from the structure or leave the ligand SMILES empty."
        )
    return free


def build_template(pdb_path, design_chain, ligand_smiles, template_path, msa_dir, aligned):
    """Write the AF3-shaped template the Protenix environment reads, and return the design chain's index.

    AF3-shaped on purpose: the adapter translates to Protenix's schema at write time, and `validate_design_chain` reads
    `sequences[i].protein.id` off this template. Every protein chain gets MSA *path* keys. A target chain takes the a3m staged for
    it (`aligned`, from staged_target_alignments); the DESIGN chain stays single-sequence, because the tool rewrites its query every
    step. A target chain with no matching alignment falls back to a single-sequence a3m with a warning: the one measured run with no
    alignment anywhere gave chain_ptm [0.885, 0.258] (the 0.258 being the target), and rewards still varied across variants.
    """
    skipped = {}
    chains = chain_sequences(pdb_path, skipped=skipped)

    # An unknown residue is dropped, shortening the chain. On the design chain that offsets every position after the gap and the
    # run still completes, so refuse.
    if skipped.get(design_chain):
        names = ", ".join(sorted(set(skipped[design_chain])))
        raise InputError(
            f"chain '{design_chain}' contains residue(s) this tool cannot represent ({names}), so the sequence it would hand the "
            f"structure predictor is shorter than the backbone being designed and every position after the first such residue "
            f"would be misaligned. Remove or substitute them and resubmit."
        )
    other = {c: v for c, v in skipped.items() if c != design_chain}
    if other:
        detail = "; ".join(f"chain {c}: {', '.join(sorted(set(v)))}" for c, v in sorted(other.items()))
        print(
            "WARNING: residues that this tool cannot represent were dropped from the target "
            f"({detail}). The reward is computed against the remaining atoms, so a complex whose binding depends on them is not "
            "the complex being scored. A chain made entirely of them is absent from the fold altogether.",
            flush=True,
        )

    if design_chain not in chains:
        raise InputError(
            f"chain '{design_chain}' has no amino-acid residues in the uploaded structure. "
            f"Chains with residues: {', '.join(sorted(chains)) or 'none'}."
        )

    # A target chain's sequence goes to Protenix as it is, and Protenix cannot read U or O. The DESIGN chain is exempt: its template
    # sequence is replaced by ProteinMPNN's sample at every fold, and that alphabet has neither letter.
    for cid, seq in chains.items():
        bad = sorted({PROTENIX_UNSUPPORTED[c] for c in seq if c in PROTENIX_UNSUPPORTED})
        if cid != design_chain and bad:
            raise InputError(
                f"target chain '{cid}' contains {' and '.join(bad)}, which Protenix cannot fold (its sequence alphabet is the 20 standard "
                "amino acids plus X), so every scoring run of this job would fail. Replace the residue (selenocysteine with cysteine, "
                "pyrrolysine with lysine) in the file and resubmit."
            )

    sequences, design_index = [], None
    unaligned_targets = []
    for i, (cid, seq) in enumerate(chains.items()):
        is_design = cid == design_chain
        if is_design:
            design_index = i
        target_a3m = None if is_design else aligned.get(seq.upper())
        if not is_design and target_a3m is None:
            unaligned_targets.append(cid)
            if aligned:
                print(
                    f"NOTE: chain {cid} ({len(seq)} residues) matched none of the {len(aligned)} staged alignment(s), whose query "
                    f"lengths are {sorted(len(q) for q in aligned)}. Falling back to single-sequence for this chain.",
                    flush=True,
                )
        sequences.append({"protein": {
            "id": [cid],
            "sequence": seq,
            # Both keys are paths (the adapter refuses an inline MSA). Only the unpaired slot takes the staged alignment: the MSA
            # worker does no cross-chain pairing, so a paired one would assert something never computed.
            "unpairedMsaPath": target_a3m or write_single_sequence_a3m(os.path.join(msa_dir, f"{cid}_unpaired.a3m"), seq),
            "pairedMsaPath": write_single_sequence_a3m(os.path.join(msa_dir, f"{cid}_paired.a3m"), seq),
            # Empty on purpose: the adapter refuses a populated one.
            "modifications": [],
            "templates": [],
        }})

    if ligand_smiles:
        # The environment raises at startup when a target SMILES is set and the template has no ligand entry.
        sequences.append({"ligand": {"id": [ligand_chain_id(chains)], "smiles": ligand_smiles}})

    os.makedirs(os.path.dirname(template_path), exist_ok=True)
    with open(template_path, "w") as f:
        json.dump({"name": "bettermpnn", "modelSeeds": [1], "sequences": sequences, "dialect": "alphafold3", "version": 1}, f, indent=2)

    print(
        f"Built Protenix template at {template_path}: {len(chains)} protein chain(s) {sorted(chains)}, design chain {design_chain} "
        f"at index {design_index}" + (f", ligand {ligand_smiles}" if ligand_smiles else ""),
        flush=True,
    )
    target_chains = [c for c in chains if c != design_chain]
    if target_chains and unaligned_targets:
        print(
            "WARNING: target chain(s) " + ", ".join(unaligned_targets) + " are folded WITHOUT a multiple-sequence alignment, so "
            "their a3m is single-sequence and the reward is computed against a target Protenix folds poorly (chain pTM around 0.26 "
            "when this was measured with no alignment at all). Scores still vary between designs, so training proceeds and the "
            "numbers look reasonable; treat their ABSOLUTE values as unreliable. This happens when no alignment was staged for the "
            "chain (give the Target Sequence input), or when the staged alignment's query does not match the chain's.",
            flush=True,
        )
    elif target_chains:
        print(f"Target chain(s) {', '.join(target_chains)} folded WITH a staged alignment ({len(aligned)} distinct alignment(s)).", flush=True)
    return design_index


def environment_section(template_path, design_index):
    """The `environment` block of the run config: the Protenix reward (replaced by a stub in the tests)."""
    return {"type": "protenix", "template_json": template_path, "design_chain_index": design_index}


def common_config(pdb_path, chain, weights, output_dir, temperature, seed):
    cfg = {
        "pdb": pdb_path,
        "chain": chain,
        "design_chain_id": chain,
        "mpnn_weights": weights,
        "output_dir": output_dir,
        "temperature": float(temperature),
    }
    # Only when the customer set one: seed=None means nondeterministic, and a default would pin every run.
    if seed is not None:
        cfg["seed"] = int(seed)
    return cfg


def build_finetune_config(pdb_path, chain, ligand_smiles, steps, temperature, seed, output_dir, work_dir, aligned, environment=None):
    """run_bettermpnn.build_finetune_config: the GRPO training config."""
    cfg = common_config(pdb_path, chain, MPNN_WEIGHTS, output_dir, temperature, seed)
    template_path = os.path.join(work_dir, "protenix_template.json")
    # Derive the design-chain index, never pin it: `chain` is a customer setting, and a hardcoded 0 only works when that chain is first.
    design_index = build_template(pdb_path, chain, ligand_smiles, template_path, os.path.join(work_dir, "msa"), aligned)
    cfg.update({
        "mode": "train",
        "steps": int(steps),
        # The GRPO group size, not a batch knob: advantages are (r - mean) / std within the group, so shrinking it degrades
        # training. Not a setting; `steps` is the cost lever.
        "variants": 8,
        "environment": (environment or environment_section)(template_path, design_index),
    })
    if ligand_smiles:
        cfg["ligand"] = {"smiles": ligand_smiles}
    return cfg


def build_generate_config(pdb_path, chain, weights, num_sequences, temperature, seed, output_dir):
    """run_bettermpnn.build_inference_config: sample sequences from a finished checkpoint, no predictor."""
    cfg = common_config(pdb_path, chain, weights, output_dir, temperature, seed)
    cfg.update({"mode": "generate", "num_sequences": int(num_sequences)})
    return cfg


# ----------------------------------------------------------------------------------------- sampling in bounded batches (predictor)

# What one `generate` call (ProteinMPNN sample, then score) holds at its peak, measured on CPU with the real v_48_020 weights: 0.54 to
# 0.80 MB per sequence-position (8 x 400, 16 x 200, 32 x 100 and 64 x 100 sequences x positions gave 799, 641, 722 and 536 KB). The
# edge features are [batch, positions, 48, ...], so a batch of n sequences over L positions needs about n * L * this much.
SAMPLE_BYTES_PER_POSITION = 800 * 1024
GPU_BUDGET_FRACTION = 0.75  # of the device's memory: the rest is the CUDA context, allocator fragmentation and the weights
CPU_BUDGET_BYTES = 4 * 2**30


def sampling_budget_bytes(device) -> int:
    """The memory one sampling batch may use on `device`: a fraction of the card's total (a stable property, so the chunk size does not
    depend on what else is running), a fixed amount on the CPU."""
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).total_memory * GPU_BUDGET_FRACTION)
    return CPU_BUDGET_BYTES


def sampling_chunk_size(n: int, positions: int, budget_bytes: int) -> int:
    """How many sequences to sample per batch: all `n` when one batch fits the budget, otherwise as many as do (at least one)."""
    return max(1, min(n, budget_bytes // (max(1, positions) * SAMPLE_BYTES_PER_POSITION)))


def generate_rows(mpnn, config, positions: int, budget_bytes: int) -> list[dict]:
    """bettermpnn.generate.generate_sequences, in batches that fit `budget_bytes`.

    A request that fits one batch IS the vendored function, called unchanged, so it samples exactly what the built-in tool samples (same
    seed, same rows). A request that does not (numSequences up to 1000 over a scaffold of up to 400 positions needs hundreds of GB in
    one batch, which the built-in's single batch cannot hold either) is sampled in consecutive chunks: the random stream is consumed
    chunk after chunk, so the rows are a function of the seed AND the chunk size, and differ from what one batch would have drawn.
    Design ids number the sequences in the order they were sampled and `duplicate_of` names the first sampled copy across all chunks,
    as in the single-batch rows; the rows are sorted by score, best first.
    """
    from dataclasses import replace

    from bettermpnn.generate import generate_sequences

    n = config.num_sequences
    chunk = sampling_chunk_size(n, positions, budget_bytes)
    if chunk >= n:
        return generate_sequences(mpnn, config)
    rows, first_copy, offset = [], {}, 0
    while offset < n:
        size = min(chunk, n - offset)
        part = generate_sequences(mpnn, replace(config, num_sequences=size))
        for row in sorted(part, key=lambda r: int(r["design_id"].rsplit("_", 1)[1])):  # back to the order they were sampled in
            i = offset + int(row["design_id"].rsplit("_", 1)[1])
            first = first_copy.setdefault(row["sequence"], i)
            rows.append({**row, "design_id": f"design_{i}", "duplicate_of": "" if first == i else f"design_{first}"})
        offset += size
    rows.sort(key=lambda r: r["score"], reverse=True)  # stable, like the vendored sort: ties stay in sampling order
    return rows


def write_config(cfg: dict, path) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return str(path)
