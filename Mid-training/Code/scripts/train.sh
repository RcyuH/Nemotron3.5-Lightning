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
# Prefer the exact Bridge checkout that this project was developed and tested
# against.  The cluster image may also contain /opt/Megatron-Bridge; putting its
# source paths first prevents that installed copy from silently winning imports.
# Set MEGATRON_BRIDGE_DIR when the workspace is mounted at a different location.
MEGATRON_BRIDGE_DIR="${MEGATRON_BRIDGE_DIR:-${CODE_DIR}/../../Megatron-Bridge}"
MEGATRON_BRIDGE_DIR="$(cd -- "$MEGATRON_BRIDGE_DIR" 2>/dev/null && pwd)" || {
  echo "ERROR: Megatron-Bridge checkout not found: ${MEGATRON_BRIDGE_DIR}" >&2
  echo "Set MEGATRON_BRIDGE_DIR to the shared checkout used by this run." >&2
  exit 1
}
BRIDGE_SRC="${MEGATRON_BRIDGE_DIR}/src"
MCORE_SRC="${MEGATRON_BRIDGE_DIR}/3rdparty/Megatron-LM"
if [[ ! -d "$BRIDGE_SRC/megatron/bridge" || ! -d "$MCORE_SRC/megatron/core" ]]; then
  echo "ERROR: Invalid Megatron-Bridge checkout: ${MEGATRON_BRIDGE_DIR}" >&2
  echo "Expected src/megatron/bridge and 3rdparty/Megatron-LM/megatron/core." >&2
  exit 1
fi
export PYTHONPATH="${BRIDGE_SRC}:${MCORE_SRC}:${CODE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false

# Fail before torchrun if Python would still resolve the cluster-installed copy.
BRIDGE_ORIGIN="$(${TRAIN_PYTHON:-python} -c 'import importlib.util; spec = importlib.util.find_spec("megatron.bridge"); print(spec.origin if spec and spec.origin else "")')"
case "$BRIDGE_ORIGIN" in
  "${BRIDGE_SRC}/"*) ;;
  *)
    echo "ERROR: Python resolved megatron.bridge from ${BRIDGE_ORIGIN:-<unknown>}, not ${BRIDGE_SRC}." >&2
    echo "Check PYTHONPATH and MEGATRON_BRIDGE_DIR before launching." >&2
    exit 1
    ;;
esac
BRIDGE_COMMIT="$(git -C "$MEGATRON_BRIDGE_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Using Megatron-Bridge: ${MEGATRON_BRIDGE_DIR} (commit ${BRIDGE_COMMIT})"
echo "Resolved megatron.bridge: ${BRIDGE_ORIGIN}"
exec "${TRAIN_PYTHON:-python}" -m torch.distributed.run \
  --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m midtraining_data.training run --config "$TRAIN_CONFIG" "$@"
