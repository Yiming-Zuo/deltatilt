"""Shared CHNO MACE series. All energies supplied to training are in eV."""

import json
from pathlib import Path
import numpy as np
from .data import write_json

WIDTHS = (32, 48, 64, 96, 128)
COUNTS = {
    (1, 32): 102320,
    (1, 48): 175488,
    (1, 64): 269136,
    (1, 96): 517872,
    (1, 128): 848528,
    (2, 96): 671856,
    (2, 128): 1090704,
}


def jobs():
    for role, count, widths, order in (
        ("reference", 4, [128], 1),
        ("fit", 12, WIDTHS, 1),
        ("test", 16, [32, 96, 128], 1),
        ("test", 16, [96, 128], 2),
    ):
        for replica in range(count):
            for width in widths:
                yield dict(molecule="chno", role=role, replica=replica, width=width, max_L=order)


def name(job):
    return "{role}-{replica:02d}-L{max_L}-c{width}".format(**job)


def seeds(role, replica, width, order, root):
    if not any(
        (j["role"], j["replica"], j["width"], j["max_L"]) == (role, replica, width, order) for j in jobs()
    ):
        raise ValueError("Unknown homologous training job")
    return tuple(
        map(
            int,
            np.random.SeedSequence(
                [root, 810, ("reference", "fit", "test").index(role), replica]
            ).generate_state(2),
        )
    )


def graph_key(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if (
        mol is None
        or Chem.GetFormalCharge(mol)
        or len(Chem.GetMolFrags(mol)) != 1
        or mol.GetRingInfo().NumRings()
    ):
        raise ValueError("Need one neutral acyclic graph")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
        if atom.GetAtomicNum() not in (1, 6, 7, 8):
            raise ValueError("Non-CHNO element")
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def prepare(train, valid, directory, *, smoke=False):
    from ase.io import read, write
    from rdkit import Chem
    from ..backends.prepare import MOLECULES

    excluded = {graph_key(v[0]) for v in MOLECULES.values()}
    splits = {key: read(path, ":", format="extxyz") for key, path in (("train", train), ("valid", valid))}
    sizes = {k: len(v) for k, v in splits.items()}
    if not smoke and sizes != {"train": 1900, "valid": 100}:
        raise ValueError("Expected 1900 training and 100 validation conformations")
    seen = set()
    for frames in splits.values():
        for a in frames:
            key = graph_key(a.info["smiles"])
            mol = Chem.AddHs(Chem.MolFromSmiles(key))
            if key in excluded or sorted(a.numbers) != sorted(z.GetAtomicNum() for z in mol.GetAtoms()):
                raise ValueError("Held-out molecule or inconsistent graph composition")
            identity = (key, a.positions.tobytes())
            if identity in seen or a.pbc.any() or not np.isfinite(a.positions).all():
                raise ValueError("Duplicate or invalid conformation")
            seen.add(identity)
            if not np.isfinite(a.info["REF_energy"]) or not np.isfinite(a.arrays["REF_forces"]).all():
                raise ValueError("Incomplete DFT labels")
            a.info["config_energy_weight"] = float(len(a) ** 2)
    elements = [1, 6, 7, 8]

    def counts(a):
        return np.bincount(a.numbers, minlength=9)[elements]

    x = np.array([counts(a) for a in splits["train"]])
    if not np.all(x.sum(0) > 0):
        raise ValueError("All four elements required")
    shift = np.linalg.lstsq(x, [a.info["REF_energy"] for a in splits["train"]], rcond=None)[0]
    scale = float(np.sqrt(np.mean(np.vstack([a.arrays["REF_forces"] for a in splits["train"]]) ** 2)))
    if not scale > 0:
        raise ValueError("Degenerate force scale")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=False)
    for key, frames in splits.items():
        for a in frames:
            a.info["REF_energy"] -= counts(a) @ shift
        write(folder / f"{key}.extxyz", frames, format="extxyz")
    write_json(
        folder / "manifest.json",
        dict(
            molecule="chno",
            sizes=sizes,
            atomic_numbers=elements,
            shifts_ev=shift.tolist(),
            training_force_rms_ev_per_angstrom=scale,
            smoke=smoke,
        ),
    )


def predict(directory, numbers, xyz, device="cpu", *, indices=None, smoke=False):
    """Apply each checkpoint to one molecule, never fit per-molecule replicas."""
    import torch
    from .training import predict_energies

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        for i, job in enumerate(jobs()):
            if indices is not None and i not in indices:
                continue
            path = Path(directory) / name(job)
            result = json.loads((path / "result.json").read_text())
            request = json.loads((path / "request.json").read_text())
            if result["parameter_count"] != COUNTS[job["max_L"], job["width"]]:
                raise ValueError("Unexpected MACE parameter count")
            if not smoke and not result["mature_replica"]:
                raise ValueError(f"Unconverged checkpoint {path}")
            if request["model"]["max_L"] != job["max_L"] or any(
                result[k] != job[k] for k in ("width", "replica", "role", "molecule")
            ):
                raise ValueError("Checkpoint identity mismatch")
            model = torch.load(
                path / "models" / Path(result["model_path"]).name, map_location=device, weights_only=False
            )
            model.eval()
            energies = predict_energies(model, numbers, xyz, device)
            yield name(job), energies * 23.060547830619 / 0.59616
    finally:
        torch.set_default_dtype(old)


def main():
    import argparse
    from .training import train

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("train")
    p.add_argument("valid")
    p.add_argument("data")
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("runs")
    t.add_argument("--index", type=int, choices=range(144), required=True)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--extend", action="store_true")
    v = sub.add_parser("predict")
    v.add_argument("runs")
    v.add_argument("geometry")
    v.add_argument("output")
    for cmd in (t, v):
        cmd.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.train, args.valid, args.data)
    elif args.action == "train":
        job = list(jobs())[args.index]
        train(
            dict(job, data_dir=args.data, device=args.device, extend=args.extend),
            Path(args.runs) / name(job),
            resume=args.resume,
        )
    else:
        if not args.output.endswith(".npz") or Path(args.output).exists():
            parser.error("Provide a new .npz output")
        with np.load(args.geometry) as z:
            ids = z["sample_ids"]
            if len(ids) != len(z["xyz"]) or len(np.unique(ids)) != len(ids):
                raise ValueError("Unaligned or repeated geometry IDs")
            np.savez(
                args.output,
                sample_ids=z["sample_ids"],
                **dict(predict(args.runs, z["numbers"], z["xyz"], args.device)),
            )


if __name__ == "__main__":
    main()
