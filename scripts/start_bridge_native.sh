#!/usr/bin/env bash
set -euo pipefail

# Native macOS launcher for the OpenHumanoid bridge + GR00T WBC control loop.
# In simulation mode this script expects the visual MuJoCo simulator to run
# in a separate process (see start_sim_native.sh). That matches GR00T's
# split-process sim path more closely than the earlier single-process hack.
#
# Usage:
#   ./scripts/start_bridge_native.sh          # simulation (default)
#   ./scripts/start_bridge_native.sh real     # real robot
#
# Prerequisites:
#   conda activate openhumanoid

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
WBC_DIR="$PROJECT_DIR/GR00T-WholeBodyControl"
BRIDGE_PORT="${BRIDGE_PORT:-8765}"
INTERFACE="${1:-sim}"
SIM_CAMERA_PORT="${SIM_CAMERA_PORT:-5555}"
SIM_CAPTURE_CAMERA="${SIM_CAPTURE_CAMERA:-head_view}"
SIM_CAPTURE_SOURCE="${SIM_CAPTURE_SOURCE:-synthetic}"
SIM_ANCHOR_RELEASE_MODE="${SIM_ANCHOR_RELEASE_MODE:-activate}"
SIM_ANCHOR_RELEASE_DELAY_S="${SIM_ANCHOR_RELEASE_DELAY_S:-1.0}"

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
export SIM_CAMERA_PORT
export SIM_CAPTURE_CAMERA
export SIM_CAPTURE_SOURCE
export SIM_ANCHOR_RELEASE_MODE
export SIM_ANCHOR_RELEASE_DELAY_S

LOOP_ARGS=(--keyboard-dispatcher-type ros)
if [ "$INTERFACE" = "real" ]; then
    LOOP_ARGS=(-- --interface real "${LOOP_ARGS[@]}")
    echo "Starting bridge + WBC (real robot) on port $BRIDGE_PORT..."
else
    LOOP_ARGS=(-- --interface sim --simulator None "${LOOP_ARGS[@]}")
    echo "Starting bridge + WBC control loop (simulation via external sim) on port $BRIDGE_PORT..."
    echo "Start ./scripts/start_sim_native.sh in another terminal first."
fi

echo "WBC dir: $WBC_DIR"
if [ "$INTERFACE" != "real" ]; then
    echo "Sim camera port: $SIM_CAMERA_PORT"
    echo "Default capture camera: $SIM_CAPTURE_CAMERA"
    echo "Capture source: $SIM_CAPTURE_SOURCE"
    echo "Sim anchor release: $SIM_ANCHOR_RELEASE_MODE (${SIM_ANCHOR_RELEASE_DELAY_S}s delay)"
fi
echo ""

exec python "$PROJECT_DIR/bridge/run_with_bridge.py" --port "$BRIDGE_PORT" "${LOOP_ARGS[@]}"
