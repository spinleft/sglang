#!/bin/bash
#SBATCH --job-name=h3-sol
#SBATCH --partition=yaoxing
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=90G
#SBATCH --output=h3-sol-%j.log
#SBATCH --error=h3-sol-%j.err

# Submit from a writable directory. Override H3_ROOT if using another checkout.
set -eo pipefail
umask 077
source /etc/profile.d/modules.sh
module load cuda/13.2
set -u
root=${H3_ROOT:-$HOME/opt/sglang}
py=${H3_PYTHON:-$HOME/.conda/envs/sol-engine/bin/python3}
host=${H3_HOST:-127.0.0.1}
port=${H3_PORT:-30010}
if [[ $host != 127.0.0.1 && $host != localhost && -z ${H3_API_KEY:-} ]]; then
    echo "Set H3_API_KEY for non-loopback access" >&2
    exit 1
fi
has_models() {
    [[ -r "$1/FL2VA/model_index.json" && -r "$1/Ref2VA/model_index.json" ]]
}
weights=${H3_MODEL_PATH:-/tmp/$USER/MiniMax-H3}
if [[ -z ${H3_MODEL_PATH:-} ]] && ! has_models "$weights"; then
    weights=$HOME/Data/models/MiniMax-H3
fi
has_models "$weights" || { echo "Missing FL2VA or Ref2VA under $weights" >&2; exit 1; }
[[ -f "$root/python/sglang/multimodal_gen/runtime/cache/minimax_h3_fbc.py" ]] || exit 1
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$(dirname "$py"):$PATH"
export HF_HOME=${HF_HOME:-$HOME/.cache/hf} HF_HUB_OFFLINE=1
export NO_PROXY="localhost,127.0.0.1,$host,${NO_PROXY:-${no_proxy:-}}"
export no_proxy=$NO_PROXY
export SGLANG_CACHE_DIT_ENABLED=false SGLANG_FIRSTBLOCKCACHE_ENABLED=true
out=${H3_LOG_DIR:-$HOME/.local/state/h3-sol}/${SLURM_JOB_ID:-manual-$$}
mkdir -p "$out"
cd "$out"
echo "Node $(hostname) port $port weights $weights logs $out/serve.log"
"$py" - "$host" "$port" "$root" <<'PY'
import socket
import sys
from pathlib import Path

import sglang
import sol_attn
import torch

if not Path(sglang.__file__).resolve().is_relative_to(Path(sys.argv[3]).resolve()):
    sys.exit("Wrong SGLang checkout")
print("SGLang", sglang.__file__, "Sol-Attn", sol_attn.__file__)
if torch.cuda.device_count() != 4:
    sys.exit("Expected four visible GPUs")
with socket.create_server((sys.argv[1], int(sys.argv[2]))):
    pass
PY

# Keep the key out of the OS command line.
"$py" -c '
import os, sys
from sglang.cli.main import main
key = os.environ.pop("H3_API_KEY", "")
if key:
    sys.argv.append("--api-key=" + key)
sys.exit(main())
' serve --model-path "$weights" --model-variant fl2va+ref2va \
    --num-gpus 4 --tp-size 1 --ulysses-degree 4 --use-fsdp-inference true \
    --performance-mode speed --attention-backend sol_attn \
    --attention-backend-config '{"tau":1.0,"thresh_type":"exact","dense_steps":10,"dense_layers":"0,1","kv_splits":1}' \
    --host "$host" --port "$port" >serve.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
client=$host
[[ $client != 0.0.0.0 ]] || client=127.0.0.1
for ((i=0; i<900; i++)); do
    kill -0 "$pid" 2>/dev/null || { echo "Startup failed, see $out/serve.log" >&2; exit 1; }
    if curl --noproxy '*' -fs -m 3 "http://$client:$port/health" >/dev/null; then
        printf 'Authorization: Bearer %s\n' "${H3_API_KEY:-}" |
            curl --noproxy '*' -fsS -m 10 -H @- "http://$client:$port/v1/models" -o models.json
        echo "READY $host:$port on $(hostname)"
        wait "$pid"
        trap - EXIT
        exit 0
    fi
    sleep 2
done
echo "Startup timed out, see $out/serve.log" >&2
exit 1
