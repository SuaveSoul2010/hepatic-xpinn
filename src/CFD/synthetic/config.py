from __future__ import annotations

import math
import os
from pathlib import Path

TEST_MODE = os.getenv("CFD_TEST_MODE", "0").lower() in {"1", "true", "yes"}

# Paths (repo-relative)
BASE_DIR = Path(__file__).resolve().parents[3]
MESH_DIR = BASE_DIR / "data" / "meshes"
_run_suffix = "_smoke" if TEST_MODE else ""
MSH_PATH = MESH_DIR / f"hepatic_lobule_multisurface{_run_suffix}.msh"
MESH_VTK_PATH = MESH_DIR / f"hepatic_lobule_multisurface{_run_suffix}.vtk"
_DATA = BASE_DIR / "data"
COLLOCATION_DIR = _DATA / f"collocation{_run_suffix}"
DATASET_DIR = _DATA / f"dataset{_run_suffix}"

FIGURE_DIR = BASE_DIR / f"figures{_run_suffix}"
VALIDATION_DIR = _DATA / f"validation{_run_suffix}"
STUDIES_DIR = _DATA / f"studies{_run_suffix}"
for _d in (DATASET_DIR, FIGURE_DIR, VALIDATION_DIR, STUDIES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

GATE1_JSON = VALIDATION_DIR / "gate1_code_verification.json"
GATE2_JSON = VALIDATION_DIR / "gate2_mesh_convergence.json"
GATE3_JSON = VALIDATION_DIR / "gate3_conservation.json"
CALIBRATION_JSON = VALIDATION_DIR / "calibration.json"
SENSITIVITY_JSON = VALIDATION_DIR / "sensitivity.json"
REPORT_PATH = VALIDATION_DIR / "VALIDATION_REPORT.md"
K_SWEEP_JSON = STUDIES_DIR / "k_sweep.json"
K_SWEEP_FIGURE = FIGURE_DIR / "k_sweep.png"
K_SWEEP_RESOLUTION_JSON = STUDIES_DIR / "k_sweep_resolution_check.json"
DATASET_INDEX = DATASET_DIR / "index.json"

# Physical Tag IDs (must match lobule_gmsh.py)
TAG_FACET_WALL = 13
TAG_INTERFACE_PV_SIN = 14
TAG_INTERFACE_HA_SIN = 15
TAG_INTERFACE_SIN_CV = 16
# boundaries between each trunk and its branch
TAG_INTERFACE_PV_TRUNK = 17
TAG_INTERFACE_HA_TRUNK = 18

# Cell tags (six mesh regions, four XPINN subdomains)
TAG_CELL_PV_BRANCH = 1
TAG_CELL_HA_BRANCH = 2
TAG_CELL_SINUSOID = 3
TAG_CELL_CV = 4
TAG_CELL_PV_TRUNK = 5
TAG_CELL_HA_TRUNK = 6
XPINN_SUBDOMAINS = {
    "portal": (TAG_CELL_PV_BRANCH, TAG_CELL_PV_TRUNK),
    "artery": (TAG_CELL_HA_BRANCH, TAG_CELL_HA_TRUNK),
    "sinusoid": (TAG_CELL_SINUSOID,),
    "central": (TAG_CELL_CV,),
}
# regions where div u = s
SOURCE_REGIONS = (TAG_CELL_PV_TRUNK, TAG_CELL_HA_TRUNK, TAG_CELL_CV)

# Lobule geometry (µm)
PORTAL_D = 25.0
ARTERY_D = 25.0
BRANCH_L = 60.0

# pore scale (one sinusoid), not the width of the bed
SIN_D = 10.0
SIN_L = 250.0

SINUSOID_TARGET_SPEED = 300e-6  # m/s, unused now but still part of the geometry hash
CENTRAL_D = 75.0
CV_R = CENTRAL_D / 2.0

PORTAL_Y = 18.0
ARTERY_Y = -18.0
CV_CENTER_Y = 0.0

# Junction and ostium layout
JUNC_START_X = 50.0
JUNC_END_X = 75.0
JUNC_WEDGE_DX = 12.0
SIN_END_X = BRANCH_L + SIN_L  # 310.0
OSTIUM_X = 312.0
CV_CENTER_X = SIN_END_X + CV_R  # 347.5

_dx_ostium = OSTIUM_X - CV_CENTER_X
OSTIUM_Y = math.sqrt(CV_R**2 - _dx_ostium**2)

# Mesh characteristic lengths (µm)
MESH_LC_COARSE = float(os.getenv("CFD_MESH_LC_COARSE", "12.0" if TEST_MODE else "4.5"))
MESH_LC_FINE = float(os.getenv("CFD_MESH_LC_FINE", "4.0" if TEST_MODE else "1.2"))

# at the sinusoid walls
MESH_LC_SINUSOID_WALL = float(os.getenv("CFD_MESH_LC_WALL", "0.9" if TEST_MODE else "0.27"))

# along the trunk chords and ostium
MESH_LC_SOURCE_EDGE = float(os.getenv("CFD_MESH_LC_SOURCE", "1.5" if TEST_MODE else "0.4"))

# Fillet between the sinusoid wall and the central vein (µm)
WALL_FILLET_R = float(os.getenv("CFD_WALL_FILLET_R", "2.0"))

# Grad-div stabilization (Pa)
GRAD_DIV_GAMMA = float(os.getenv("CFD_GRAD_DIV_GAMMA", "100.0"))

# Physical parameters (SI)
RHO_VAL = 1060.0  # kg/m^3
MU_VAL = 0.0035  # Pa.s
K_VAL = 1e-13  # m^2

# Prescribed flow (SI)
PORTAL_TARGET_SPEED = 450e-6  # m/s, mean in the terminal portal venule
Q_TOTAL = PORTAL_TARGET_SPEED * PORTAL_D * 1e-6 / 0.75  # m^2/s per m thickness
PORTAL_FLOW_FRACTION = 0.75

# Collocation / XPINN sampling
COLLOCATION_SEED = 0
SPARSE_OBS_RATIO = 0.05
OBS_NOISE_STD = 0.01

# trunk chords are sampled so the source jump shows up in training
COLLOCATION_POINTS = {
    "domains": {"portal": 2000, "artery": 2000, "sinusoid": 6000, "central": 2000},
    "interfaces": {"portal_sinusoid": 500, "artery_sinusoid": 500,
                   "sinusoid_central": 500, "portal_trunk": 300, "artery_trunk": 300},
    "boundaries": {"wall": 1200},
}


# Calibration target
PORTAL_CENTRAL_GRADIENT_TARGET_PA = 400.0  # ~3 mmHg, mid normal range
MMHG_PER_PA = 1.0 / 133.322

K_LITERATURE = (
    ("dual-continuum lobule model, tissue (ideal, phi 0.476)", 1.230e-12,
     "healthy", "Coombe, Rezania & Tuszynski (2022) Front Syst Biol 2:926923"),
    ("dual-continuum lobule model, sinusoid (phi 0.785)", 1.125e-12,
     "healthy", "Coombe, Rezania & Tuszynski (2022) Front Syst Biol 2:926923"),
    ("dual-continuum lobule model, tissue (base, phi 0.238)", 7.35e-14,
     "healthy", "Coombe, Rezania & Tuszynski (2022) Front Syst Biol 2:926923"),
    ("dual-continuum lobule model, tissue (ECM, phi 0.119)", 6.883e-14,
     "healthy", "Coombe, Rezania & Tuszynski (2022) Front Syst Biol 2:926923"),
    ("corrosion cast + micro-CT, central-vein direction", 3.64e-14,
     "healthy human", "Debbaut et al. (2012) J Biomech 45:2338"),
    ("corrosion cast + micro-CT, circumferential", 1.75e-14,
     "healthy human", "Debbaut et al. (2012) J Biomech 45:2338"),
    ("corrosion cast + micro-CT, radial", 1.56e-14,
     "healthy human", "Debbaut et al. (2012) J Biomech 45:2338"),
)


def permeability_context(permeability):
    values = [v for _, v, _, _ in K_LITERATURE]
    low, high = min(values), max(values)
    return {
        "permeability_m2": permeability,
        "published_healthy_range_m2": [low, high],
        "within_published_healthy_range": bool(low <= permeability <= high),
        "ratio_to_published": {name: permeability / value
                               for name, value, _, _ in K_LITERATURE},
        "note": ("No fibrosis stage is assigned: published healthy-liver "
                 "permeabilities span ~2 decades by measurement method, "
                 "wider than any staging bin. Clinical state is classified "
                 "from the portal-central gradient instead."),
    }

OPERATING_POINTS = {
    "grad03": 3.0,           # mid of the 1-5 mmHg normal portosystemic range
    "grad06": 6.0,           # above normal, below the CSPH threshold
    "grad10": 10.0,          # clinically significant portal hypertension
    "grad12": 12.0,          # variceal bleeding risk
}
CLINICAL_STATE = {
    "grad03": "normal portosystemic gradient (1-5 mmHg)",
    "grad06": "elevated, below the CSPH threshold",
    "grad10": "clinically significant portal hypertension (>=10 mmHg)",
    "grad12": "variceal bleeding risk (>=12 mmHg)",
}
HVPG_THRESHOLDS = ((0.0, "normal portosystemic gradient (1-5 mmHg)"),
                   (5.0, "elevated, below the CSPH threshold"),
                   (10.0, "clinically significant portal hypertension (>=10 mmHg)"),
                   (12.0, "variceal bleeding risk (>=12 mmHg)"))


def clinical_state(gradient_mmhg):
    state = HVPG_THRESHOLDS[0][1]
    for threshold, name in HVPG_THRESHOLDS:
        if gradient_mmhg >= threshold:
            state = name
    return state

PRODUCTION_POINT = "grad03"


def dataset_path(name):
    return DATASET_DIR / f"hepatic_xpinn_{name}.npz"


PRODUCTION_DATASET = dataset_path(PRODUCTION_POINT)


def mesh_fingerprint():
    import hashlib
    if not MSH_PATH.exists():
        return None
    digest = hashlib.sha256()
    with open(MSH_PATH, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_fingerprint():
    import hashlib, json
    keys = ("PORTAL_D", "ARTERY_D", "SIN_D", "SIN_L", "CENTRAL_D",
            "BRANCH_L", "PORTAL_Y", "ARTERY_Y", "JUNC_START_X", "JUNC_END_X",
            "JUNC_WEDGE_DX", "OSTIUM_X", "CV_CENTER_X", "CV_R", "WALL_FILLET_R",
            "MESH_LC_COARSE", "MESH_LC_FINE", "MESH_LC_SINUSOID_WALL",
            "MESH_LC_SOURCE_EDGE", "MU_VAL", "RHO_VAL", "K_VAL", "GRAD_DIV_GAMMA",
            "Q_TOTAL", "PORTAL_FLOW_FRACTION", "SINUSOID_TARGET_SPEED",
            "PORTAL_CENTRAL_GRADIENT_TARGET_PA")
    values = {k: globals()[k] for k in keys if k in globals()}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


DATASET_VERSION = "1.0.0"

def git_commit():
    import subprocess
    try:
        result = subprocess.run(
            ["git", "-C", str(BASE_DIR), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5)
        if result.returncode:
            return None
        dirty = subprocess.run(["git", "-C", str(BASE_DIR), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return result.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def provenance():
    return {"mesh_file": MSH_PATH.name,
            "mesh_sha256": mesh_fingerprint(),
            "geometry_sha256": geometry_fingerprint(),
            "dataset_version": DATASET_VERSION,
            "git_commit": git_commit()}
