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
SIM_ENV_NAME="${SIM_ENV_NAME:-apple_tabletop}"
SIM_ENABLE_IMAGE_PUBLISH="${SIM_ENABLE_IMAGE_PUBLISH:-0}"
SIM_CAMERA_PORT="${SIM_CAMERA_PORT:-5555}"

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

SIM_ARGS=(--interface sim --simulator mujoco --env_name "$SIM_ENV_NAME")
PYTHON_EXEC=python

if [ "$SIM_ENABLE_ELASTIC_BAND" = "1" ]; then
    SIM_ARGS+=(--enable_elastic_band)
else
    SIM_ARGS+=(--no-enable_elastic_band)
fi

if [ "$SIM_ENABLE_IMAGE_PUBLISH" = "1" ]; then
    SIM_ARGS+=(--enable_offscreen --enable_image_publish --camera_port "$SIM_CAMERA_PORT")
else
    SIM_ARGS+=(--no-enable_offscreen)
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
echo "Environment: $SIM_ENV_NAME"
echo "Elastic band: $SIM_ENABLE_ELASTIC_BAND"
echo "Image publish: $SIM_ENABLE_IMAGE_PUBLISH"
echo "Camera port: $SIM_CAMERA_PORT"
echo ""

exec "$PYTHON_EXEC" \
    "$WBC_DIR/decoupled_wbc/control/main/teleop/run_sim_loop.py" \
    "${SIM_ARGS[@]}"
