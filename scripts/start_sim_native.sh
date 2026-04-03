#!/usr/bin/env bash
set -euo pipefail

# Native macOS launcher for the honest GR00T MuJoCo sim process.
# Default mode is visual/onscreen and must run in the foreground under
# mjpython because MuJoCo's passive viewer requires the macOS main thread.
#
# For automated checks you can run headless:
#   SIM_ONSCREEN=0 ./scripts/start_sim_native.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
WBC_DIR="$PROJECT_DIR/GR00T-WholeBodyControl"
SIM_ONSCREEN="${SIM_ONSCREEN:-1}"
SIM_ENABLE_ELASTIC_BAND="${SIM_ENABLE_ELASTIC_BAND:-1}"

if [ ! -d "$WBC_DIR/decoupled_wbc" ]; then
    echo "ERROR: GR00T-WholeBodyControl not found at $WBC_DIR"
    echo "Run:  cd $PROJECT_DIR && git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git"
    exit 1
fi

CONDA_PREFIX="${CONDA_PREFIX:-}"
if [ -z "$CONDA_PREFIX" ] || [[ "$CONDA_PREFIX" != *openhumanoid* ]]; then
    echo "ERROR: conda 'openhumanoid' environment is not active."
    echo "Run:  conda activate openhumanoid"
    exit 1
fi

export PYTHONPATH="$WBC_DIR:${PYTHONPATH:-}"

SIM_ARGS=(--interface sim --simulator mujoco)
PYTHON_EXEC=python

if [ "$SIM_ENABLE_ELASTIC_BAND" = "1" ]; then
    SIM_ARGS+=(--enable_elastic_band)
else
    SIM_ARGS+=(--no-enable_elastic_band)
fi

if [ "$SIM_ONSCREEN" = "1" ]; then
    MJPYTHON="$CONDA_PREFIX/bin/mjpython"
    if [ ! -x "$MJPYTHON" ]; then
        echo "ERROR: mjpython not found at $MJPYTHON"
        echo "Run: conda activate openhumanoid && pip install mujoco"
        exit 1
    fi
    PYTHON_EXEC="$MJPYTHON"
    SIM_ARGS+=(--enable_onscreen)
    echo "Starting visual MuJoCo sim with mjpython..."
else
    SIM_ARGS+=(--no-enable_onscreen)
    echo "Starting headless MuJoCo sim..."
fi

echo "WBC dir: $WBC_DIR"
echo "Elastic band: $SIM_ENABLE_ELASTIC_BAND"
echo ""

exec "$PYTHON_EXEC" \
    "$WBC_DIR/decoupled_wbc/control/main/teleop/run_sim_loop.py" \
    "${SIM_ARGS[@]}"
