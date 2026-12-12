#!/usr/bin/env bash
# Stage the hashed wheelhouse in the untimed preparation of the Halo inference image.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: bash competition/verification/prepare-judge-client.sh BUNDLE.tar SHA256 NEW_CLIENT_DIRECTORY" >&2
    exit 2
fi
[[ "$2" =~ ^[0-9a-f]{64}$ ]] || { echo "Expected a lowercase SHA-256" >&2; exit 2; }
archive=$(realpath "$1")
prefix=$(realpath -m "$3")
[[ ! -e "$prefix" ]] || { echo "Client directory already exists" >&2; exit 2; }
printf '%s  %s\n' "$2" "$archive" | sha256sum --check --status
engine_python=$(command -v python)
"$engine_python" -c 'import platform, sys; assert (sys.version_info[:3], sys.platform, platform.machine()) == ((3, 12, 3), "linux", "x86_64"), "expected image CPython 3.12.3 on Linux x86_64"'
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
tar -xf "$archive" -C "$stage"
# The serving image sets package constraints for its GPU engine. The separate
# client has its own complete hash lock and must inherit no engine constraints.
client_env=(env -i HOME="$stage" PATH="$PATH" LANG=C.UTF-8 UV_OFFLINE=1 UV_NO_PYTHON_DOWNLOADS=1 UV_NO_CONFIG=1)
"${client_env[@]}" uv venv --offline --python "$engine_python" "$prefix"
"${client_env[@]}" uv pip install --offline --python "$prefix/bin/python" --no-index --find-links "$stage/wheelhouse" --require-hashes -r "$stage/requirements.txt"
"${client_env[@]}" uv pip check --python "$prefix/bin/python"
"${client_env[@]}" PYTHONPATH="$(realpath "$(dirname "$0")/../..")" HF_HUB_OFFLINE=1 "$prefix/bin/python" - <<'PY'
from transformers import AutoTokenizer
import bm25s
import pyarrow.parquet
from sklearn.isotonic import IsotonicRegression

from competition.verification.generation.grading import grade
from eval import judge

if not grade("maths", r"\frac{1}{2}", {"answer": "0.5"}):
    raise RuntimeError("Synthetic Math-Verify import check failed")
PY
