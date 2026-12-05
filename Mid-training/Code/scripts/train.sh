#!/usr/bin/env bash
# Execute once per node, inside the matching Megatron-Bridge CUDA environment.
set -euo pipefail
: "${TRAIN_CONFIG:?Set TRAIN_CONFIG to the training YAML}"
: "${GPUS_PER_NODE:?Set GPUS_PER_NODE}"
: "${NNODES:?Set NNODES}"
: "${NODE_RANK:?Set NODE_RANK for this node}"
: "${MASTER_ADDR:?Set MASTER_ADDR to rank-0 node address}"
: "${MASTER_PORT:?Set MASTER_PORT to a free shared port}"
CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${CODE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
exec "${TRAIN_PYTHON:-python}" -m torch.distributed.run \
  --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m midtraining_data.training run --config "$TRAIN_CONFIG" "$@"
