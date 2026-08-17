#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

refresh=false
case "${1:-}" in
    "") ;;
    --refresh) refresh=true ;;
    *)
        echo "Usage: scripts/install_latest_stable.sh [--refresh]" >&2
        exit 2
        ;;
esac

if [[ "$(git rev-parse --show-toplevel)" != "$repo_root" ]]; then
    echo "Refusing to run outside the SimpleTuner repository root." >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    if ! command -v curl >/dev/null 2>&1; then
        echo "curl is required to install uv." >&2
        exit 1
    fi
    curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
export SIMPLETUNER_UNPIN_REQUIREMENTS="1"

uv python install 3.13
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.13 .venv
fi

python_version="$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$python_version" != "3.13" ]]; then
    echo "Existing .venv uses Python $python_version; Python 3.13 is required." >&2
    exit 1
fi

lock_file="requirements/latest-stable.lock"
if [[ "$refresh" == true || ! -f "$lock_file" ]]; then
    uv pip compile requirements/latest-stable.in \
        --python .venv/bin/python \
        --index-strategy unsafe-best-match \
        --emit-index-url \
        --only-binary vllm \
        --prerelease if-necessary \
        --resolution highest \
        --upgrade \
        --output-file "$lock_file"
fi

uv pip sync "$lock_file" --python .venv/bin/python --index-strategy unsafe-best-match --reinstall-package simpletuner
uv pip check --python .venv/bin/python

.venv/bin/python - <<'PY'
import caption_flow
import simpletuner
import torch
import vllm

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA")

print(f"SimpleTuner {simpletuner.__version__}")
print(f"CaptionFlow {getattr(caption_flow, '__version__', 'installed')}")
print(f"vLLM {vllm.__version__}")
print(f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}; GPU {torch.cuda.get_device_name(0)}")
PY

timeout 60 .venv/bin/simpletuner --help >/dev/null
timeout 60 .venv/bin/caption-flow --help >/dev/null

uv cache clean
rm -rf "${XDG_CACHE_HOME:-$HOME/.cache}/pip"
rm -rf "$repo_root/build" "$repo_root/dist" "$repo_root/simpletuner.egg-info"
find "$repo_root" -path "$repo_root/.venv" -prune -o -type d -name "__pycache__" -exec rm -rf {} +

echo "Latest-stable SimpleTuner installation verified successfully."
