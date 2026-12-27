#!/usr/bin/env bash
# Activate the RoboSafeJanus conda env, then exec the requested command from the
# RoboSafeJanus project root. This is the image ENTRYPOINT, so `docker run ... <cmd>`
# runs <cmd> inside the activated env (default <cmd> is an interactive bash).
set -e

source /root/miniconda3/etc/profile.d/conda.sh
conda activate RoboSafeJanus

cd /workspace/RoboSafeJanus

exec "$@"
