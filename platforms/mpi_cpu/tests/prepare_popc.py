"""Export the pinned openMICRON POPC snapshots for the optional MPI tests."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


# openMICRON 242130492b83cdaf961155776651f2c385607332
CASE = Path("cases/popc_bilayer_periodic")
INPUTS = {
    CASE / "approved_system.xml": "17e28a66dd9eaeb255811e790cf99001a057cc6986cac024a2b7739aade3270e",
    CASE / "reference_results.npz": "87f75c8b2201b417416b249b2967fe60da3a4ad0bc42e93e5bd715f81399ecb2",
    Path("coordinates/bilayer.npz"): "db7a9562ee8883587e7f54d405404aa9b32bfbd01c90d615a8aa110006c06cb4",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="openMICRON tests/fixtures/isolf_physics directory")
    parser.add_argument("output", type=Path, help="directory for the exported test inputs")
    args = parser.parse_args()
    for relative, expected in INPUTS.items():
        if hashlib.sha256((args.source / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected fixture digest for {relative}")

    with np.load(args.source / "coordinates/bilayer.npz", allow_pickle=False) as coords, \
            np.load(args.source / CASE / "reference_results.npz", allow_pickle=False) as ref:
        labels = coords["frame_labels"].tolist()
        if labels != ref["frame_labels"].tolist():
            raise ValueError("Frame order differs between positions and reference results")
        # The reference array axis is independent of the XML force group.
        names = ref["force_names"].tolist()
        terms = [names.index(name) for name in ("harmonic_bond", "harmonic_angle", "repulsion_attraction")]
        positions = coords["positions_nm"]
        energies = ref["energies_kj_mol"][:, terms]
        forces = ref["forces_kj_mol_nm"][:, terms]
        totals = ref["total_energy_kj_mol"]
        total_forces = ref["total_forces_kj_mol_nm"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "system.xml").write_bytes((args.source / CASE / "approved_system.xml").read_bytes())
    with (args.output / "full_frames.txt").open("w", encoding="ascii") as output:
        for i, label in enumerate(labels):
            print(label, file=output)
            np.savetxt(output, positions[i], fmt="%.17g")
            for mask in range(2, 16, 2):
                if mask == 14:
                    # Use the saved full-system result for the all-groups check.
                    energy, force = totals[i], total_forces[i]
                else:
                    selected = [j for j in range(3) if mask & (1 << (j+1))]
                    energy = energies[i, selected].sum()
                    force = forces[i, selected].sum(axis=0)
                print(mask, format(energy, ".17g"), file=output)
                np.savetxt(output, force, fmt="%.17g")


if __name__ == "__main__":
    main()
