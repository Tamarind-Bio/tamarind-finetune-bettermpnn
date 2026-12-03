"""CPU smoke for BetterMPNN: the REAL GRPO loop (vendored trainer, ProteinMPNN sampling and log-probabilities, advantages, Adam
update) and the REAL predictor, with ONE stub: the Protenix reward is replaced by tests/stub_env.py, a deterministic helix-fraction
score. Nothing in the Protenix environment, the image, or a GPU is exercised here (see the README's "Not built or run").

The structure fixture is built in code (a synthetic two-chain helix); the ProteinMPNN starting weights are the public
dauparas/ProteinMPNN file (6.7 MB, MIT), downloaded once to a temp folder and checked against a sha256; the tests that need torch
and those weights skip when either is unavailable. No data file is committed.
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytest.importorskip("tamarind")
pytest.importorskip("yaml")

import bettermpnn_job as job  # noqa: E402
import train  # noqa: E402

WEIGHTS_URL = "https://github.com/dauparas/ProteinMPNN/raw/8907e6671bfbfc92303b5f79c4b5e6ce47cdef57/vanilla_model_weights/v_48_020.pt"
WEIGHTS_SHA256 = "c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd"

THREE = {"A": "ALA", "E": "GLU", "L": "LEU", "K": "LYS", "G": "GLY", "S": "SER", "V": "VAL", "D": "ASP", "T": "THR", "I": "ILE"}


def write_pdb(path: Path, chains: dict, hetero_mse_in: str | None = None, numbering: dict | None = None, hetero: dict | None = None) -> Path:
    """A synthetic complex: each chain a helix of CA/N/C/O atoms (enough for ProteinMPNN's featuriser). chains: {id: sequence}.

    numbering: {id: [one residue label per residue]}, a label being a number or a number plus an insertion code ("12A", "-3");
    the default is 1, 2, 3 ... per chain. hetero: {id: {residue index: residue name}} writes those residues as HETATM records."""
    lines, serial = [], 1
    for chain_index, (cid, seq) in enumerate(chains.items()):
        for i, aa in enumerate(seq):
            label = str((numbering or {}).get(cid, range(1, len(seq) + 1))[i])
            resseq = f"{int(label[:-1]):4d}{label[-1]}" if label[-1].isalpha() else f"{int(label):4d} "
            angle = math.radians(100 * i)
            ca = (2.3 * math.cos(angle) + 12.0 * chain_index, 2.3 * math.sin(angle), 1.5 * i)
            atoms = {
                "N": (ca[0] - 1.2, ca[1] - 0.3, ca[2] - 0.4),
                "CA": ca,
                "C": (ca[0] + 1.1, ca[1] - 0.5, ca[2] + 0.5),
                "O": (ca[0] + 1.4, ca[1] - 1.5, ca[2] + 1.0),
            }
            other = (hetero or {}).get(cid, {}).get(i)  # a residue written as HETATM under this name (SEC, PYL ...)
            record = "HETATM" if (hetero_mse_in == cid and i == 2) or other else "ATOM  "
            resname = other or ("MSE" if record == "HETATM" else THREE[aa])
            for name, (x, y, z) in atoms.items():
                lines.append(
                    f"{record}{serial:5d} {name:<4} {resname:>3} {cid}{resseq}   {x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {name[0]:>2}"
                )
                serial += 1
        lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


TARGET = "GSKVTEIDLK"
DESIGN = "AELKGSVDTIAELKGSVDTI"


# ---------------------------------------------------------------------------------------------- contract and inputs (CI)


def test_decorated_block_is_what_the_platform_will_read():
    from tamarind.finetune.decorators import registered

    block = registered("training_run")["block"]
    assert block["objective"] == {"metric": "train/mean_reward", "mode": "max"}
    assert block["timeoutHours"] == 16
    hp = block["hyperparameters"]
    assert set(hp) == {"steps", "temperature", "seed"}
    assert (hp["steps"]["default"], hp["steps"]["min"], hp["steps"]["max"]) == (40, 1, 40)
    assert (hp["temperature"]["default"], hp["temperature"]["min"], hp["temperature"]["max"]) == (0.3, 0.01, 1.0)
    assert "default" not in hp["seed"] and (hp["seed"]["min"], hp["seed"]["max"]) == (0, 4294967295)
    assert len(block["plots"]) <= 12
    predictor = registered("predictor")["block"]
    assert {i["name"] for i in predictor["inputs"]} == {"inputFile", "chain", "numSequences", "temperature", "seed"}
    assert [c["name"] for c in predictor["producedOutputs"][0]["columns"]] == [
        "design_id", "sequence", "score", "sequence_length", "duplicate_of"]
    assert (predictor["gpuType"], predictor["memory"]) == ("T4", "8Gi")
    config = json.loads((ROOT / "config.json").read_text())
    names = {entry["name"] for entry in config["inputs"]}
    assert not names & set(hp)
    assert not names & {"model", "modelId", "baseModel", "trainingJob", "task"}
    msa = [e for e in config["inputs"] if e.get("usesMsa")]
    assert len(msa) == 1 and msa[0]["type"] == "sequence"


def test_structure_checks_match_the_built_in_submit_checks(tmp_path):
    pdb = write_pdb(tmp_path / "a.pdb", {"A": DESIGN, "B": TARGET})
    job.check_structure(str(pdb), "A")
    job.check_structure(str(pdb), "B")
    with pytest.raises(job.InputError, match="Chain 'C' is not a protein chain.*A, B"):
        job.check_structure(str(pdb), "C")
    empty = tmp_path / "empty.pdb"
    empty.write_text("HETATM    1  C1  LIG A   1       0.0   0.0   0.0\nEND\n")
    with pytest.raises(job.InputError, match="no ATOM records"):
        job.check_structure(str(empty), "A")
    big = write_pdb(tmp_path / "big.pdb", {"A": "ALEK" * 101})
    with pytest.raises(job.InputError, match="exceeds the maximum of 400"):
        job.check_structure(str(big), "A")


# The size cap and the design chain are checked against the positions ProteinMPNN's parser builds: it walks every residue NUMBER from
# a chain's lowest to its highest (a placeholder X for each number the file skips, one position per insertion code), so a chain
# numbered 1 and 9999 is featurised as 9999 positions. (id, chains, write_pdb options, design chain, positions ProteinMPNN reads
# per chain, refusal regex or None).
SIZE_CASES = [
    ("consecutive", {"A": DESIGN, "B": TARGET}, {}, "A", {"A": 20, "B": 10}, None),
    ("a gap that stays under the cap", {"A": DESIGN, "B": TARGET}, {"numbering": {"A": [*range(1, 11), *range(21, 31)]}}, "A",
     {"A": 30, "B": 10}, None),
    ("negative numbers and an insertion code", {"A": DESIGN, "B": TARGET},
     {"numbering": {"A": [-3, -2, -1, 1, 2, "2A", 3, *range(4, 17)]}}, "A", {"A": 21, "B": 10}, None),
    ("HETATM MSE is read, a terminal HETATM SEC is not", {"A": DESIGN, "B": TARGET}, {"hetero_mse_in": "A", "hetero": {"A": {19: "SEC"}}},
     "A", {"A": 19, "B": 10}, None),
    ("an interior HETATM SEC is a placeholder", {"A": DESIGN, "B": TARGET}, {"hetero": {"A": {9: "SEC"}}}, "A", {"A": 20, "B": 10}, None),
    ("design chain numbered 1 and 9999", {"A": "AE", "B": TARGET}, {"numbering": {"A": [1, 9999]}}, "A",
     {"A": 9999, "B": 10}, "reads 10009 positions"),
    ("a gap in the target chain", {"A": DESIGN, "B": TARGET}, {"numbering": {"B": [*range(1, 6), *range(500, 505)]}}, "A",
     {"A": 20, "B": 504}, "reads 524 positions"),
    ("insertion codes push it past the cap", {"A": "ALEK" * 100 + "A"}, {"numbering": {"A": [*range(1, 400), "399A", "399B"]}}, "A",
     {"A": 401}, "reads 401 positions"),
    ("a chain id ProteinMPNN cannot read", {"-": DESIGN, "B": TARGET}, {}, "-", {"B": 10}, "cannot be redesigned"),
]


@pytest.mark.parametrize("case", SIZE_CASES, ids=[c[0] for c in SIZE_CASES])
def test_the_size_cap_counts_the_positions_proteinmpnn_reads(tmp_path, case):
    _, chains, options, chain, lengths, refusal = case
    pdb = write_pdb(tmp_path / "a.pdb", chains, **options)
    assert job.mpnn_chain_lengths(str(pdb)) == lengths
    if refusal:
        with pytest.raises(job.InputError, match=refusal):
            job.check_structure(str(pdb), chain)
    else:
        job.check_structure(str(pdb), chain)


@pytest.mark.parametrize("case", SIZE_CASES, ids=[c[0] for c in SIZE_CASES])
def test_the_position_count_equals_what_the_vendored_parser_builds(tmp_path, case):
    """Differential: mpnn_chain_lengths is a text mirror (this module is imported without torch); the parser is the truth."""
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from bettermpnn.mpnn.protein_mpnn_utils import parse_PDB

    _, chains, options, _, lengths, _ = case
    pdb = write_pdb(tmp_path / "a.pdb", chains, **options)
    parsed = parse_PDB(str(pdb))[0]
    assert {k.removeprefix("seq_chain_"): len(v) for k, v in parsed.items() if k.startswith("seq_chain_")} == lengths


def test_a_residue_number_the_parser_cannot_read_is_refused_before_it_crashes_there(tmp_path):
    pdb = write_pdb(tmp_path / "a.pdb", {"A": DESIGN, "B": TARGET})
    pdb.write_text(pdb.read_text().replace("ALA A   1 ", "ALA A  x1 ", 1))
    with pytest.raises(job.InputError, match="residue number this tool cannot read"):
        job.check_structure(str(pdb), "A")


def test_sequences_come_from_ca_atoms_and_modified_residues_keep_their_place(tmp_path):
    pdb = write_pdb(tmp_path / "a.pdb", {"A": DESIGN, "B": TARGET}, hetero_mse_in="B")
    seqs = job.chain_sequences(str(pdb))
    assert seqs["A"] == DESIGN
    assert len(seqs["B"]) == len(TARGET) and seqs["B"][2] == "M"  # MSE counted as M, no position lost


def test_target_alignments_are_matched_by_their_query_not_their_filename(tmp_path):
    pdb = write_pdb(tmp_path / "a.pdb", {"A": DESIGN, "B": TARGET})
    msa = tmp_path / "msas"
    msa.mkdir()
    # filename index 1 holds a DIFFERENT chain's alignment; index 2 holds the target's (ColabFold style: '#' header, '>101' name)
    (msa / "1.a3m").write_text("#12\t1\n>101\nMKTAYIAKQRQ\n>hit\nMKTAYIAKQRQ\n")
    (msa / "2.a3m").write_text(f"#{len(TARGET)}\t1\n>101\n{TARGET}\n>hit\n{TARGET.lower()[:5]}--{TARGET[7:]}\n")
    aligned = job.staged_target_alignments(str(msa))
    assert set(aligned) == {"MKTAYIAKQRQ", TARGET}
    template = tmp_path / "work" / "t.json"
    index = job.build_template(str(pdb), "A", "CCO", str(template), str(tmp_path / "work" / "msa"), aligned)
    data = json.loads(template.read_text())
    assert index == 0
    protein = {s["protein"]["id"][0]: s["protein"] for s in data["sequences"] if "protein" in s}
    assert protein["B"]["unpairedMsaPath"] == str(msa / "2.a3m")  # content match, not index
    assert protein["A"]["unpairedMsaPath"].endswith("A_unpaired.a3m")  # the design chain is always single-sequence
    assert Path(protein["A"]["unpairedMsaPath"]).read_text() == f">query\n{DESIGN}\n"
    assert any("ligand" in s and s["ligand"]["smiles"] == "CCO" and s["ligand"]["id"] == ["L"] for s in data["sequences"])


LIGAND_ID_CASES = [
    ("two chains: the built-in's first choice", "AB", "L", None),
    ("L is taken: the next preferred", "LA", "X", None),
    ("every preferred id is taken: the first other id", "LXYZWVU0123456789", "A", None),
    ("the first other ids are taken too", "LXYZWVU0123456789AB", "C", None),
    ("every id ProteinMPNN reads is taken", "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789", None, "uses every one-character chain id"),
]


@pytest.mark.parametrize("case", LIGAND_ID_CASES, ids=[c[0] for c in LIGAND_ID_CASES])
def test_the_ligand_gets_a_chain_id_no_protein_chain_uses(tmp_path, case):
    """The built-in's allocator (the first of "LXYZWVU0123456789" not in use) raised a bare StopIteration for a structure that
    uses all seventeen; ids it could allocate are unchanged, and the rest come from the other ids ProteinMPNN reads."""
    _, chain_ids, expected, refusal = case
    pdb = write_pdb(tmp_path / "a.pdb", {c: "AE" for c in chain_ids})  # one two-residue chain per id
    template = tmp_path / "work" / "t.json"
    if refusal:
        with pytest.raises(job.InputError, match=refusal):
            job.build_template(str(pdb), chain_ids[0], "CCO", str(template), str(tmp_path / "msa"), {})
        return
    job.build_template(str(pdb), chain_ids[0], "CCO", str(template), str(tmp_path / "msa"), {})
    ligand = [s["ligand"] for s in json.loads(template.read_text())["sequences"] if "ligand" in s]
    assert [entry["id"] for entry in ligand] == [[expected]] and expected not in chain_ids


@pytest.mark.parametrize(
    ("hetero", "refusal"),
    [
        pytest.param({"B": {4: "SEC"}}, "target chain 'B' contains selenocysteine", id="a SEC in the target chain"),
        pytest.param({"B": {4: "PYL"}}, "target chain 'B' contains pyrrolysine", id="a PYL in the target chain"),
        pytest.param({"A": {4: "SEC"}}, None, id="a SEC in the design chain is replaced by the sample at every fold"),
    ],
)
def test_a_target_chain_protenix_cannot_read_is_refused_up_front(tmp_path, hetero, refusal):
    """Protenix's input parser has no letter for U or O (a direct lookup of the 20 standard letters plus X): every fold would raise
    in its data loader, the trainer would run every step and only then report zero updates. The built-in sends the same sequence."""
    pdb = write_pdb(tmp_path / "a.pdb", {"A": DESIGN, "B": TARGET}, hetero=hetero)
    template = tmp_path / "work" / "t.json"
    if refusal:
        with pytest.raises(job.InputError, match=refusal):
            job.build_template(str(pdb), "A", None, str(template), str(tmp_path / "msa"), {})
        assert not template.exists()  # nothing half-written for the run to pick up
    else:
        job.build_template(str(pdb), "A", None, str(template), str(tmp_path / "msa"), {})
        assert template.exists()


def test_a_design_chain_with_an_unknown_residue_is_refused(tmp_path):
    pdb = write_pdb(tmp_path / "a.pdb", {"A": DESIGN, "B": TARGET})
    text = pdb.read_text().replace("GLU A   2", "UNK A   2")
    pdb.write_text(text)
    with pytest.raises(job.InputError, match="cannot represent"):
        job.build_template(str(pdb), "A", None, str(tmp_path / "t.json"), str(tmp_path / "msa"), {})


def test_missing_protenix_data_fails_with_the_sentinel_names(tmp_path):
    with pytest.raises(RuntimeError, match="checkpoint/protenix_base_20250630_v1.0.0.pt"):
        job.check_protenix_data(str(tmp_path))
    for prefix, name in job.PROTENIX_SENTINELS:
        (tmp_path / prefix).mkdir()
        (tmp_path / prefix / name).write_text("x")
    assert job.check_protenix_data(str(tmp_path)) == str(tmp_path)


# ---------------------------------------------------------------------------------------------- real GRPO loop (needs torch + weights)


@pytest.fixture(scope="module")
def weights():
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    cache = Path(os.environ.get("BETTERMPNN_TEST_WEIGHTS", Path(tempfile.gettempdir()) / "bettermpnn-test-weights" / "v_48_020.pt"))
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(WEIGHTS_URL, timeout=120) as response:  # noqa: S310 - a pinned public URL
                cache.write_bytes(response.read())
        except OSError as exc:
            pytest.skip(f"ProteinMPNN weights unavailable offline: {exc}")
    if hashlib.sha256(cache.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        pytest.skip("cached ProteinMPNN weights do not match the pinned sha256")
    return cache


@pytest.fixture
def stubbed(monkeypatch, tmp_path, weights):
    """Point the job at the public weights, fake Protenix data, and the stub reward; run in a temp run dir."""
    import bettermpnn.environment as environments

    data = tmp_path / "protenix_data"
    for prefix, name in job.PROTENIX_SENTINELS:
        (data / prefix).mkdir(parents=True)
        (data / prefix / name).write_text("stub")  # the files only have to exist: the stub reward never opens them
    monkeypatch.setattr(job, "MPNN_WEIGHTS", str(weights))
    monkeypatch.setattr(job, "PROTENIX_DATA_DIR", str(data))
    monkeypatch.setattr(job, "check_protenix_data", lambda root=str(data): root)
    monkeypatch.setattr(job, "environment_section", lambda template, index: {"type": "stub"})
    monkeypatch.setitem(environments.ENVIRONMENTS, "stub", "stub_env:StubEnvironment")
    run_dir = tmp_path / "run"
    pdb = write_pdb(tmp_path / "scaffold.pdb", {"A": DESIGN, "B": TARGET})
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run_dir))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("inputFile", str(pdb))
    monkeypatch.setenv("chain", "A")
    monkeypatch.setenv("steps", "4")
    monkeypatch.setenv("seed", "7")
    monkeypatch.delenv("STUB_FAIL", raising=False)
    return {"run_dir": run_dir, "pdb": pdb}


def _registered(run_dir: Path) -> Path:
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
    live = [r for r in records if (Path(r["path"]) / "mpnn_final.pt").is_file()]
    return Path(max(live, key=lambda r: r["metrics"]["train/mean_reward"])["path"])


def test_training_reports_per_step_reward_and_registers_the_final_policy(stubbed):
    train.main()
    run_dir = stubbed["run_dir"]
    checked = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "train/mean_reward:max",
         "--require-file", "mpnn_final.pt", "--require-file", "tamarind_sidecar.json", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    curve = [r for r in rows if "step" in r and "train/step_seconds" in r]
    assert [r["step"] for r in curve] == [1, 2, 3, 4]  # 1-based, one per GRPO step
    for key in ("train/mean_reward", "train/max_reward", "train/min_reward", "train/loss", "train/kl", "train/policy_loss",
                "train/n_failed", "train/iptm", "train/ptm", "train/mean_pae", "train/updated"):
        assert key in curve[0], key
    assert all(r["train/updated"] == 1.0 and r["train/policy_moved"] == 1.0 for r in curve)  # and each update moved the weights
    # the registered checkpoint: the last step's metrics, the final policy, and the sidecar the predictor and a human read
    chosen = _registered(run_dir)
    assert {p.name for p in chosen.iterdir()} >= {"mpnn_final.pt", "tamarind_sidecar.json", "training_results.json"}
    record = json.loads((run_dir / "checkpoints.jsonl").read_text().splitlines()[-1])
    assert record["step"] == 4 and record["metrics"]["train/mean_reward"] == curve[-1]["train/mean_reward"]
    sidecar = json.loads((chosen / "tamarind_sidecar.json").read_text())
    assert sidecar["chain"] == "A" and sidecar["design_chain_length"] == len(DESIGN) and sidecar["scaffold_residues"] == len(DESIGN) + len(TARGET)
    assert sidecar["scaffold_sha256"] == hashlib.sha256(stubbed["pdb"].read_bytes()).hexdigest()
    summary = rows[-1]
    assert summary["final/train/updates"] == 4 and "step" not in summary
    # the policy moved: the registered weights differ from the starting ones
    import torch

    start = torch.load(job.MPNN_WEIGHTS, map_location="cpu", weights_only=False)["model_state_dict"]
    end = torch.load(chosen / "mpnn_final.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    assert any(not torch.equal(start[k], end[k]) for k in start)
    # cleanup_predictions (on by default) leaves no per-variant fold directory of any step on the output volume, input or prediction,
    # while the best variant's structure of every step was copied out before its directory went
    for folder in ("af3_inputs", "af3_predictions"):
        assert [p.name for p in (run_dir / folder).iterdir()] == [], folder
    best = sorted(run_dir.glob("step*_best_var*"))
    assert len(best) == 4 and all(next(d.glob("bound_target.cif")).read_text().startswith("step_") for d in best)


def test_a_run_whose_every_fold_fails_fails_loudly_and_registers_nothing(stubbed, monkeypatch):
    monkeypatch.setenv("STUB_FAIL", "1")
    monkeypatch.setenv("steps", "2")
    with pytest.raises(RuntimeError, match="0 updates"):
        train.main()
    assert not (stubbed["run_dir"] / "checkpoints.jsonl").exists()


def test_a_run_whose_every_step_scores_its_variants_alike_changes_nothing_and_fails_loudly(stubbed, monkeypatch):
    """Equal rewards give zero advantages, and while the policy equals the reference the KL gradient is zero too: the optimizer step the
    trainer counts as an update changes no weight. The built-in's own guard (no update applied) does not see it, so the starting
    weights would be registered as the trained policy with train/updates equal to the step count."""
    monkeypatch.setenv("STUB_EQUAL", "1")
    monkeypatch.setenv("steps", "2")
    with pytest.raises(RuntimeError, match="changed the policy in 0 of 2 step"):
        train.main()
    assert not (stubbed["run_dir"] / "checkpoints.jsonl").exists()  # nothing registered
    rows = [json.loads(line) for line in (stubbed["run_dir"] / "metrics.jsonl").read_text().splitlines()]
    steps = [r for r in rows if "train/updated" in r]
    assert [(r["train/updated"], r["train/policy_moved"]) for r in steps] == [(1.0, 0.0), (1.0, 0.0)]  # an update ran; no weight moved


def test_the_sidecar_reports_the_length_of_the_sequences_proteinmpnn_designs(stubbed, monkeypatch, tmp_path):
    gapped = write_pdb(tmp_path / "gapped.pdb", {"A": DESIGN, "B": TARGET}, numbering={"A": [*range(1, 11), *range(21, 31)]})
    monkeypatch.setenv("inputFile", str(gapped))
    monkeypatch.setenv("steps", "2")
    train.main()
    sidecar = json.loads((_registered(stubbed["run_dir"]) / "tamarind_sidecar.json").read_text())
    assert sidecar["design_chain_length"] == 30  # 20 residues, 10 skipped numbers: the sampled sequences are 30 long


def test_predictor_samples_sorted_scored_sequences_from_the_registered_policy(stubbed, tmp_path):
    train.main()
    weights_dir = _registered(stubbed["run_dir"])
    out = tmp_path / "predictions.csv"
    command = [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "train.py:BettermpnnSampler", "--weights", str(weights_dir),
               "--input", f"inputFile={stubbed['pdb']}", "--input", "chain=A", "--input", "numSequences=12", "--input", "seed=3"]
    env = {**os.environ, "TAMARIND_RUN_DIR": str(tmp_path / "predict_run")}
    done = subprocess.run([*command, "--out", str(out)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-3000:]
    import csv

    rows = list(csv.DictReader(out.open()))
    assert list(rows[0]) == ["design_id", "sequence", "score", "sequence_length", "duplicate_of"]
    assert len(rows) == 12
    scores = [float(r["score"]) for r in rows]
    assert scores == sorted(scores, reverse=True) and all(s <= 0 for s in scores)  # mean log-probability, best first
    assert all(len(r["sequence"]) == len(DESIGN) and int(float(r["sequence_length"])) == len(DESIGN) for r in rows)
    first = {}  # repeats are reported against the copy sampled FIRST (lowest design number), whatever the sort order
    for r in sorted(rows, key=lambda r: int(r["design_id"].split("_")[1])):
        first.setdefault(r["sequence"], r["design_id"])
    for r in rows:
        assert r["duplicate_of"] == ("" if first[r["sequence"]] == r["design_id"] else first[r["sequence"]])
    again = tmp_path / "again.csv"
    subprocess.run([*command, "--out", str(again)], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert [r["sequence"] for r in csv.DictReader(again.open())] == [r["sequence"] for r in rows]  # the seed makes it reproducible
    checked = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(stubbed["run_dir"]), "--objective", "train/mean_reward:max", "--predictions", str(out),
         "--columns", "design_id,sequence,score,sequence_length,duplicate_of"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_predictor_refuses_a_chain_that_is_not_in_the_structure(stubbed, tmp_path):
    train.main()
    sampler = train.BettermpnnSampler()
    sampler.load(_registered(stubbed["run_dir"]))
    with pytest.raises(RuntimeError, match="Chain 'Z' is not a protein chain"):
        sampler.predict({"inputFile": str(stubbed["pdb"]), "chain": "Z"})
    with pytest.raises(RuntimeError, match="Number of sequences"):
        sampler.predict({"inputFile": str(stubbed["pdb"]), "chain": "A", "numSequences": 5000})


# ---------------------------------------------------------------------------------------------- sampling in bounded batches


@pytest.mark.parametrize(
    ("n", "positions", "budget_gib", "expected"),
    [
        (20, 400, 11.3, 20),  # the default request fits one batch on a T4 (11.3 GiB is 75% of its memory): the vendored function is called unchanged
        (1000, 10, 11.3, 1000),  # a tiny scaffold fits a thousand sequences in one batch
        (1000, 400, 11.3, 37),  # the advertised maximum over the largest scaffold: 37 per batch at 11.3 GiB (about a T4 at 75%)
        (1000, 400, 0.0001, 1),  # a budget below one sequence still samples one at a time
        (7, 30, 0.0, 1),
    ],
)
def test_sampling_batch_size_follows_the_memory_budget(n, positions, budget_gib, expected):
    assert job.sampling_chunk_size(n, positions, int(budget_gib * 2**30)) == expected


def _generate_config(pdb, num_sequences, temperature=0.3, redesign=()):
    from bettermpnn.config import Config, DesignConfig

    return Config(mode="generate", pdb=str(pdb), chain="A", design_chain_id="A", num_sequences=num_sequences,
                  temperature=temperature, design=DesignConfig(redesign_residues=list(redesign)))


def _spy_sample(monkeypatch, mpnn):
    """Record the batch size of every call to ProteinMPNN's sampler."""
    sizes, original = [], mpnn.sample

    def sample(pdb_path, chain, n, *args, **kwargs):
        sizes.append(n)
        return original(pdb_path, chain, n, *args, **kwargs)

    monkeypatch.setattr(mpnn, "sample", sample)
    return sizes


def test_a_request_too_big_for_one_batch_is_sampled_in_bounded_chunks(weights, tmp_path, monkeypatch):
    from bettermpnn.mpnn import MPNNModel

    pdb = write_pdb(tmp_path / "scaffold.pdb", {"A": DESIGN, "B": TARGET})
    positions = sum(job.mpnn_chain_lengths(str(pdb)).values())
    mpnn = MPNNModel.load(str(weights), device="cpu")
    sizes = _spy_sample(monkeypatch, mpnn)
    budget = 3 * positions * job.SAMPLE_BYTES_PER_POSITION  # three sequences per batch

    train.set_seed(5)
    config = _generate_config(pdb, 7, redesign=["A3"])  # one designed position: the sequences repeat, within and across chunks
    rows = job.generate_rows(mpnn, config, positions, budget)

    assert sizes == [3, 3, 1]  # bounded batches, not one batch of seven
    assert len(rows) == 7
    assert sorted(r["design_id"] for r in rows) == sorted(f"design_{i}" for i in range(7))  # each sampled sequence once, numbered globally
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
    assert all(len(r["sequence"]) == len(DESIGN) and r["sequence_length"] == len(DESIGN) for r in rows)
    first = {}  # a repeat names the first sampled copy ACROSS chunks
    for r in sorted(rows, key=lambda r: int(r["design_id"].split("_")[1])):
        first.setdefault(r["sequence"], r["design_id"])
    assert any(first[r["sequence"]] != r["design_id"] and int(r["design_id"].split("_")[1]) >= 3 for r in rows), "no repeat across chunks"
    for r in rows:
        assert r["duplicate_of"] == ("" if first[r["sequence"]] == r["design_id"] else first[r["sequence"]])
    train.set_seed(5)
    assert job.generate_rows(mpnn, config, positions, budget) == rows  # the seed still reproduces it


def test_a_request_that_fits_one_batch_is_the_vendored_function_unchanged(weights, tmp_path, monkeypatch):
    from bettermpnn.generate import generate_sequences
    from bettermpnn.mpnn import MPNNModel

    pdb = write_pdb(tmp_path / "scaffold.pdb", {"A": DESIGN, "B": TARGET})
    mpnn = MPNNModel.load(str(weights), device="cpu")
    sizes = _spy_sample(monkeypatch, mpnn)
    train.set_seed(9)
    expected = generate_sequences(mpnn, _generate_config(pdb, 7, temperature=0.3))
    train.set_seed(9)
    assert job.generate_rows(mpnn, _generate_config(pdb, 7, temperature=0.3), 30, 10 * 2**30) == expected
    assert sizes == [7, 7]


def test_the_predictor_batches_a_large_request_by_the_positions_of_the_whole_structure(weights, tmp_path, monkeypatch):
    pdb = write_pdb(tmp_path / "scaffold.pdb", {"A": DESIGN, "B": TARGET})  # 30 positions across both chains
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / train.CHECKPOINT_FILE).write_bytes(Path(weights).read_bytes())  # the starting policy has the trained policy's format
    sampler = train.BettermpnnSampler()
    sampler.load(artifact)
    sizes = _spy_sample(monkeypatch, sampler.mpnn)
    monkeypatch.setattr(job, "sampling_budget_bytes", lambda device: 4 * 30 * job.SAMPLE_BYTES_PER_POSITION)
    rows = sampler.predict({"inputFile": str(pdb), "chain": "A", "numSequences": 9, "temperature": 0.3, "seed": 1})
    assert sizes == [4, 4, 1] and len(rows) == 9
