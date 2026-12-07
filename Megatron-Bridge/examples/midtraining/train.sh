#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bridge="$(cd -- "$here/../.." && pwd)"
export PYTHONPATH="$bridge/src:$bridge/3rdparty/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Use the cluster's current Python environment; launching never installs dependencies.
python_bin="${TRAIN_PYTHON:-$(command -v python || command -v python3)}"
runner=("$python_bin")
if command -v uv >/dev/null 2>&1; then
    runner=(uv run --quiet --no-project --offline --python "$python_bin" python)
fi
for arg in "$@"; do
    case "$arg" in
        --help|-h|--check-data) exec "${runner[@]}" "$here/train.py" "$@" ;;
    esac
done
nnodes="${NNODES:-1}"
if [[ "$nnodes" == 1 ]]; then
    rendezvous=(--standalone)
else
    rendezvous=(--node-rank "${NODE_RANK:?set NODE_RANK on each node}"
                --master-addr "${MASTER_ADDR:?set MASTER_ADDR on all nodes}"
                --master-port "${MASTER_PORT:-29500}")
fi
exec "${runner[@]}" -m torch.distributed.run --nnodes "$nnodes" \
    --nproc-per-node "${GPUS_PER_NODE:-8}" "${rendezvous[@]}" "$here/train.py" "$@"
