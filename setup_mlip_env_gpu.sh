#!/usr/bin/env bash
set -euo pipefail

CONDA_BASE="$HOME/miniforge3"
ENV_NAME="mlip_bench"
ENV_PY="$CONDA_BASE/envs/$ENV_NAME/bin/python"

source "$CONDA_BASE/etc/profile.d/conda.sh"
CONDA_BIN="conda"
command -v mamba >/dev/null 2>&1 && CONDA_BIN="mamba"

echo "=== [0/5] Checking NVIDIA GPU driver ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "  [WARN] nvidia-smi not found! CUDA will install, but GPU may be inactive."
fi

echo "=== [1/5] Checking isolated environment '$ENV_NAME' (HEAVY GPU/CUDA mode) ==="
conda clean --lock >/dev/null 2>&1 || true
if [ ! -x "$ENV_PY" ]; then
    "$CONDA_BIN" create -n "$ENV_NAME" python=3.11 pip git -c conda-forge -y
else
    echo "  -> [OK] Python already exists at $ENV_PY"
fi

PIP_CMD=("$ENV_PY" -m pip install --prefer-binary --retries 20 --timeout 180)
"$ENV_PY" -m pip install --upgrade pip --retries 20 --timeout 180 -q

echo "=== [2/5] Checking core scientific packages ==="
MISSING_CORE=()
for pkg_pair in "numpy:numpy" "pandas:pandas" "scipy:scipy" "matplotlib:matplotlib" "yaml:pyyaml" "requests:requests" "tqdm:tqdm" "ase:ase"; do
    mod="${pkg_pair%%:*}"
    whl="${pkg_pair##*:}"
    if ! "$ENV_PY" -c "import $mod" >/dev/null 2>&1; then
        MISSING_CORE+=("$whl")
    fi
done
if [ "${#MISSING_CORE[@]}" -gt 0 ]; then
    echo "  -> Installing missing wheels: ${MISSING_CORE[*]}"
    "${PIP_CMD[@]}" "${MISSING_CORE[@]}"
else
    echo "  -> [OK] Core scientific wheels already installed"
fi

echo "=== [3/5] Checking CUDA-enabled PyTorch (~2.8-3.2 GB) ==="
if "$ENV_PY" -c "import sys, torch; print('  -> [OK] PyTorch', torch.__version__, '| CUDA build:', torch.version.cuda, '| GPU active:', torch.cuda.is_available()); sys.exit(0 if torch.version.cuda else 1)" 2>/dev/null; then
    :
else
    echo "  -> Installing/upgrading PyTorch with CUDA support..."
    "$ENV_PY" -m pip uninstall -y torch torchvision torchaudio >/dev/null 2>&1 || true
    "${PIP_CMD[@]}" torch
fi

echo "=== [4/5] Checking MACE (mace-torch) and AIMNet2 ==="
if ! "$ENV_PY" -c "import mace.calculators" >/dev/null 2>&1; then
    echo "  -> Installing mace-torch..."
    "${PIP_CMD[@]}" mace-torch
else
    echo "  -> [OK] mace-torch already installed"
fi

if ! "$ENV_PY" -c "
try:
    import aimnet.calculators
except ImportError:
    import aimnet2calc
" >/dev/null 2>&1; then
    echo "  -> Installing AIMNet2 (aimnetcentral)..."
    "${PIP_CMD[@]}" "git+https://github.com/isayevlab/aimnetcentral.git" || \
    "${PIP_CMD[@]}" "git+https://github.com/zubatyuk/aimnet2calc.git"
else
    echo "  -> [OK] AIMNet2 calculator already installed"
fi

echo "=== [5/5] Final Verification & Repo Schema Check ==="
"$ENV_PY" - << 'PYEOF'
import pathlib, pandas as pd, torch, ase, mace.calculators as mc

aim_pkg = "MISSING"
for name in ("aimnet.calculators", "aimnet2calc"):
    try:
        __import__(name)
        aim_pkg = name
        break
    except ImportError:
        pass

gpu_str = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU fallback)"
print(f"  PyTorch    : {torch.__version__} | CUDA build: {torch.version.cuda} | GPU: {gpu_str}")
print(f"  ASE        : {ase.__version__}")
print(f"  MACE funcs : mace_off={hasattr(mc, 'mace_off')}, mace_omol={hasattr(mc, 'mace_omol')}")
print(f"  AIMNet2 pkg: {aim_pkg}")

base = pathlib.Path.cwd()
for rel in [
    "results_block3_dft_bsse/Merged_SAPT0_vs_DFT_BSSE_42Dimers.csv",
    "results_block4_qtaim_nci/Merged_SAPT0_DFT_QTAIM_42Dimers.csv",
    "results_block5_methoxy_water/Block5A_Torsion_Scans_Raw.csv",
    "results_block5_methoxy_water/Block5A_Torsion_Thermodynamics_300K.csv",
    "results_block5_methoxy_water/Block5B_Hydration_Main_Summary.csv",
]:
    p = base / rel
    if p.exists():
        df = pd.read_csv(p, nrows=1)
        print(f"  [FOUND] {rel} -> cols={list(df.columns[:8])} (total {len(df.columns)})")
    else:
        print(f"  [ABSENT] {rel}")

for sdir in ["results_block5_methoxy_water/structures_5a_scans", "results_block5_methoxy_water/structures_5b_water"]:
    sp = base / sdir
    if sp.exists():
        files = sorted(x.name for x in sp.glob("*.xyz"))
        print(f"  [XYZ] {sdir}: {len(files)} files, sample={files[:5]}")
PYEOF

echo "=== [READY] GPU Environment '$ENV_NAME' is verified! ==="
