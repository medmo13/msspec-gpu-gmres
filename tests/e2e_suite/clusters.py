"""Pure ASE cluster builders for all baseline, boundary, and extended regimes."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111

from tests.e2e_suite import RESULTS_DIR

# 15 baseline systems + C2_cu111_r75 + C5_w110_r65 (exact match to m4_jctc_enrichment.py)
BASELINE_CASES: dict[str, dict[str, Any]] = {
    "C1_cu111_r45":      {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 4.5,  "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 28},
    "C2_cu111_r75":      {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 7.5,  "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 86},
    "C3_cu111_r95":      {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 188},
    "S4_cu111_rattled":  {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 150.0, "level": "3p", "rattle": 0.08, "cap": 60,  "expected_na": 188},
    "C5_w110_r65":       {"formula": "W",   "structure": "bcc",        "a": 3.165, "emitter": "W",  "hkl": [1, 1, 0], "radius": 6.5,  "ke": 100.0, "level": "4f", "rattle": 0.0,  "cap": 60,  "expected_na": 42},
    "C6_cu111_r120":     {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 12.0, "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 356},
    "C7_cu111_r140":     {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 14.0, "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 534},
    "C8_cu111_r165":     {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 16.5, "ke": 150.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 852},
    "S1_w110_e6_r80":    {"formula": "W",   "structure": "bcc",        "a": 3.165, "emitter": "W",  "hkl": [1, 1, 0], "radius": 8.0,  "ke": 6.0,   "level": "4f", "rattle": 0.0,  "cap": 120, "expected_na": 82},
    "S2_ir111_e26_r90":  {"formula": "Ir",  "structure": "fcc",        "a": 3.839, "emitter": "Ir", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 26.0,  "level": "4f", "rattle": 0.0,  "cap": 120, "expected_na": 119},
    "S3_rh111_e27_r90":  {"formula": "Rh",  "structure": "fcc",        "a": 3.803, "emitter": "Rh", "hkl": [1, 1, 1], "radius": 9.0,  "ke": 27.0,  "level": "3d", "rattle": 0.0,  "cap": 120, "expected_na": 131},
    "H3_cu111_e500_r60": {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 6.0,  "ke": 500.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 49},
    "H1_cu111_e300_r95": {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 300.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 188},
    "H2_cu111_e500_r95": {"formula": "Cu",  "structure": "fcc",        "a": 3.615, "emitter": "Cu", "hkl": [1, 1, 1], "radius": 9.5,  "ke": 500.0, "level": "3p", "rattle": 0.0,  "cap": 60,  "expected_na": 188},
    "M1_mgo001_r95":     {"formula": "MgO", "structure": "rocksalt",   "a": 4.212, "emitter": "Mg", "hkl": [0, 0, 1], "radius": 9.5,  "ke": 150.0, "level": "2p", "rattle": 0.0,  "cap": 60,  "expected_na": 229},
    "M2_gaas110_r95":    {"formula": "GaAs","structure": "zincblende", "a": 5.653, "emitter": "Ga", "hkl": [1, 1, 0], "radius": 9.5,  "ke": 150.0, "level": "3d", "rattle": 0.0,  "cap": 60,  "expected_na": 91},
    "M3_srtio3_001_r90": {"custom": "perovskite_srtio3",               "a": 3.905, "emitter": "Ti", "hkl": [0, 0, 1], "radius": 9.0,  "ke": 150.0, "level": "2p", "rattle": 0.0,  "cap": 60,  "expected_na": 210},
}

AU2SN_RAW_MS: Path = RESULTS_DIR / "exp_au2sn" / "raw" / "best_0059.ms"


def build_baseline_cluster(case_spec_or_id: str | dict[str, Any], rattle_override: float | None = None) -> Atoms:
    """Build deterministic ASE cluster matching benchmarks/m4_jctc_enrichment.py."""
    c = BASELINE_CASES[case_spec_or_id] if isinstance(case_spec_or_id, str) else case_spec_or_id
    if c.get("custom") == "perovskite_srtio3":
        a = float(c["a"])
        cell = Atoms(
            symbols=["Sr", "Ti", "O", "O", "O"],
            scaled_positions=[
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            cell=[a, a, a],
            pbc=True,
        )
    else:
        cell = bulk(c["formula"], crystalstructure=c["structure"], a=float(c["a"]), cubic=True)

    cell.set_tags([0 if s == c["emitter"] else 1 for s in cell.get_chemical_symbols()])
    normal = np.asarray(c["hkl"], float) @ cell.cell.reciprocal()
    normal /= np.linalg.norm(normal)
    heights = [
        abs(np.dot(cell.cell[i], np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3])))
        / np.linalg.norm(np.cross(cell.cell[(i + 1) % 3], cell.cell[(i + 2) % 3]))
        for i in range(3)
    ]
    radius = float(c["radius"])
    reach = radius + 3.0 * max(cell.cell.lengths()) + 3.0
    reps = int(math.ceil(2.0 * reach / min(heights))) + 1
    block = cell.repeat((reps, reps, reps))
    block.positions -= block.positions.mean(axis=0)
    block.rotate(normal, (0, 0, 1), center=(0, 0, 0))
    z = block.positions[:, 2]
    tags = block.get_tags()
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < 2.0 * max(cell.cell.lengths()))], 2))[::-1]
    surface = levels[np.argmin(np.abs(levels))]
    below = [lv for lv in levels if lv <= surface + 1e-6]
    holding = [lv for lv in below if np.any((np.abs(z - lv) < 0.02) & (tags == 0) & window)]
    emitter_level = holding[0]
    cands = np.where((np.abs(z - emitter_level) < 0.02) & (tags == 0))[0]
    emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter_idx]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cl = block[keep]
    cl.absorber = int(np.where(np.linalg.norm(cl.positions, axis=1) < 1e-6)[0][0])
    cl.set_pbc(False)

    rattle = float(c.get("rattle", 0.0)) if rattle_override is None else float(rattle_override)
    if rattle > 0.0:
        rng = np.random.default_rng(42)
        pos = cl.positions.copy()
        disp = rng.normal(0.0, rattle, size=pos.shape)
        disp[cl.absorber] = 0.0
        cl.positions = pos + disp
    return cl


def build_cu_dimer(bond_a: float = 2.55) -> Atoms:
    """Build 2-atom Cu dimer (boundary na=2 cluster)."""
    cl = Atoms(symbols=["Cu", "Cu"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, float(bond_a)]], pbc=False)
    cl.absorber = 0
    return cl


def build_cu807_cluster(radius_a: float = 9.5, emitter_plane: int = 2) -> Atoms:
    """Build Cu(111) cluster matching benchmarks/exp_cu807_benchmark.py."""
    a = 3.615
    cell = bulk("Cu", crystalstructure="fcc", a=a, cubic=True)
    z_hat = np.array([1.0, 1.0, 1.0], dtype=float) / math.sqrt(3.0)
    x_hat = np.array([1.0, 1.0, -2.0], dtype=float) / math.sqrt(6.0)
    y_hat = np.cross(z_hat, x_hat)
    y_hat /= np.linalg.norm(y_hat)
    rot = np.vstack([x_hat, y_hat, z_hat])

    reach = radius_a + 3.0 * a + 3.0
    reps = int(math.ceil(2.0 * reach / a)) + 1
    block = cell.repeat((reps, reps, reps))
    pos = block.positions - block.positions.mean(axis=0)
    pos = pos @ rot.T

    z = pos[:, 2]
    window = np.hypot(pos[:, 0], pos[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < 2.0 * a)], 3))[::-1]
    surface = float(levels[np.argmin(np.abs(levels))])
    below = [float(lv) for lv in levels if lv <= surface + 1e-4]
    emitter_level = below[emitter_plane]

    cands = np.where(np.abs(z - emitter_level) < 0.02)[0]
    emitter_idx = int(cands[int(np.argmin(np.hypot(pos[cands, 0], pos[cands, 1])))])
    pos = pos - pos[emitter_idx]

    z_surf = surface - emitter_level
    r = np.linalg.norm(pos, axis=1)
    keep = (r <= radius_a + 1e-6) & (pos[:, 2] <= z_surf + 0.02)
    pos_keep = pos[keep]
    absorber = int(np.where(np.linalg.norm(pos_keep, axis=1) < 1e-6)[0][0])

    cl = Atoms(symbols=["Cu"] * len(pos_keep), positions=pos_keep, pbc=False)
    cl.absorber = absorber
    return cl


def build_ag001_cluster(radius_ang: float = 5.5, plane_idx: int = 1) -> Atoms:
    """Build Ag(001) cluster matching benchmarks/exp_ag001_benchmark.py."""
    a = 4.0853
    cell = bulk("Ag", crystalstructure="fcc", a=a, cubic=True)
    reach = radius_ang + 4.0 * a + 3.0
    reps = int(math.ceil(2.0 * reach / a)) + 1
    block = cell.repeat((reps, reps, reps))
    block.positions -= block.positions.mean(axis=0)
    z = block.positions[:, 2]
    window = np.hypot(block.positions[:, 0], block.positions[:, 1]) < reach * 0.5
    levels = np.unique(np.round(z[window & (np.abs(z) < max(4.0 * a, radius_ang + 2.0 * a))], 3))[::-1]
    surface = levels[int(np.argmin(np.abs(levels)))]
    below = [lv for lv in levels if lv <= surface + 1e-6]
    emitter_level = below[plane_idx]
    cands = np.where(np.abs(z - emitter_level) < 0.02)[0]
    emitter_idx = cands[int(np.argmin(np.hypot(block.positions[cands, 0], block.positions[cands, 1])))]
    block.positions -= block.positions[emitter_idx]
    r = np.linalg.norm(block.positions, axis=1)
    keep = (r <= radius_ang) & (block.positions[:, 2] <= (surface - emitter_level) + 0.02)
    cl = block[keep]
    cl.absorber = int(np.where(np.linalg.norm(cl.positions, axis=1) < 1e-6)[0][0])
    cl.set_pbc(False)
    return cl


def build_sbag111_cluster(cfg: str = "cfg1", radius: float = 13.0, a: float = 4.0853) -> Atoms:
    """Build Sb/Ag(111) cluster matching benchmarks/exp_sbag111_benchmark.py."""
    slab = fcc111("Ag", size=(17, 17, 7), a=a)
    pos = slab.get_positions()
    ztop = pos[:, 2].max()
    cands = np.where(np.abs(pos[:, 2] - ztop) < 0.05)[0]
    cx, cy = pos[:, 0].mean(), pos[:, 1].mean()
    ei = cands[int(np.argmin(np.hypot(pos[cands, 0] - cx, pos[cands, 1] - cy)))]
    rel = pos - pos[ei]

    l2 = np.where((rel[:, 2] < -1.5) & (rel[:, 2] > -3.0))[0]
    j0 = l2[int(np.argmin(np.hypot(rel[l2, 0], rel[l2, 1])))]
    ang = math.atan2(rel[j0, 1], rel[j0, 0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    rel = rel @ rot.T

    keep = np.linalg.norm(rel, axis=1) <= radius
    s_pos = rel[keep].copy()
    ai = int(np.argmin(np.linalg.norm(s_pos, axis=1)))
    s_pos -= s_pos[ai]
    syms = ["Ag"] * len(s_pos)
    syms[ai] = "Sb"

    a_nn = a / math.sqrt(2.0)
    r_2nn = math.sqrt(3.0) * a_nn
    top_2nn = np.where((np.abs(s_pos[:, 2]) < 0.05) & (np.abs(np.hypot(s_pos[:, 0], s_pos[:, 1]) - r_2nn) < 0.15))[0]
    c2_idx, c3_idx = [], []
    for idx in top_2nn:
        ang_deg = math.degrees(math.atan2(s_pos[idx, 1], s_pos[idx, 0])) % 360.0
        if any(abs((ang_deg - t + 180.0) % 360.0 - 180.0) < 5.0 for t in (0.0, 120.0, 240.0)):
            c2_idx.append(idx)
        else:
            c3_idx.append(idx)
    if cfg == "cfg2":
        for idx in c2_idx:
            syms[idx] = "Sb"
    elif cfg == "cfg3":
        for idx in c3_idx:
            syms[idx] = "Sb"
    elif cfg == "cfg4":
        for idx in c2_idx + c3_idx:
            syms[idx] = "Sb"

    cl = Atoms(symbols=syms, positions=s_pos, pbc=False)
    cl.absorber = ai
    return cl


def load_au2sn_cluster(radius_a: float = 9.0, emitter_idx: int = 0) -> Atoms | None:
    """Read-only parser for results/exp_au2sn/raw/best_0059.ms (returns None if absent)."""
    if not AU2SN_RAW_MS.exists():
        return None
    txt = AU2SN_RAW_MS.read_text(errors="replace")
    syms: list[str] = []
    pos_list: list[list[float]] = []
    emits: list[list[float]] = []
    in_emit = False
    n_em = 0
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("add cluster atom"):
            parts = s.split()
            syms.append(parts[3])
            pos_list.append([float(parts[5]), float(parts[6]), float(parts[7])])
        elif s.startswith("emitters "):
            in_emit = True
            n_em = int(s.split()[1])
        elif in_emit:
            parts = s.split()
            if len(parts) >= 3:
                try:
                    emits.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    if len(emits) == n_em:
                        in_emit = False
                except ValueError:
                    in_emit = False
    if not emits or emitter_idx >= len(emits):
        return None

    pos = np.asarray(pos_list, dtype=float)
    emit_xyz = np.asarray(emits[emitter_idx], dtype=float)
    rel = pos - emit_xyz
    dist = np.linalg.norm(rel, axis=1)
    idx = np.where(dist <= float(radius_a))[0]
    sub_syms = [syms[i] for i in idx]
    sub_pos = rel[idx].copy()
    abs_i = int(np.argmin(np.linalg.norm(sub_pos, axis=1)))
    sub_pos -= sub_pos[abs_i]
    cl = Atoms(symbols=sub_syms, positions=sub_pos, pbc=False)
    cl.absorber = abs_i
    return cl


def build_cluster_by_spec(spec: dict[str, Any]) -> Atoms | None:
    """Unified dispatcher used by worker_exec and dry-run validation."""
    kind = spec.get("kind", "baseline")
    if kind == "baseline":
        return build_baseline_cluster(spec["case_id"], rattle_override=spec.get("rattle_override"))
    if kind == "dimer":
        return build_cu_dimer(bond_a=float(spec.get("bond_a", 2.55)))
    if kind == "exp_cu807":
        return build_cu807_cluster(
            radius_a=float(spec.get("radius_a", 9.5)),
            emitter_plane=int(spec.get("emitter_plane", 2)),
        )
    if kind == "exp_ag001":
        return build_ag001_cluster(
            radius_ang=float(spec.get("radius_a", 5.5)),
            plane_idx=int(spec.get("plane_idx", 1)),
        )
    if kind == "exp_sbag111":
        return build_sbag111_cluster(
            cfg=str(spec.get("cfg", "cfg1")),
            radius=float(spec.get("radius_a", 13.0)),
        )
    if kind == "exp_au2sn":
        return load_au2sn_cluster(
            radius_a=float(spec.get("radius_a", 9.0)),
            emitter_idx=int(spec.get("emitter_idx", 0)),
        )
    raise ValueError(f"Unknown cluster kind: {kind}")
