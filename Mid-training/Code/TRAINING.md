# Mid-training trên Megatron-Bridge

Code custom ở `src/midtraining_data/training/`; dùng training loop, distributed optimizer,
masked next-token loss và checkpoint của Megatron-Bridge trong workspace. Không sửa
training loop, `nemotron/`, hoặc submodule Megatron-LM.

## Quyết định hiện tại

- Khởi tạo từ snapshot local **NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16**
  (cùng tokenizer của data prep); không cần internet, `hf_model`/`hf_revision` không
  tham gia vào recipe runtime.
- Mặc định train backbone + experts + embedding/output + MTP và để router thích nghi
  theo CPT. Có thể đặt `freeze_router: true` cho một ablation đóng băng toàn bộ router,
  kể cả MTP.
- BF16; AdamW distributed, beta `(0.9, 0.95)`, eps `1e-8`, clip grad `1.0`.
  LR, warmup, weight decay, batch, số bước và parallelism chỉnh trong YAML.
- MTP mặc định hai bước dùng shared/repeated head, loss coefficient `0.1`; đặt
  `mtp_layers: 0` để tắt. Đây là mid-training, không phải recipe chỉ train MTP healing.
- B200 khoảng 10 nodes: người dùng tự sizing. YAML để TP/PP/CP/EP/ETP bằng 1 như
  placeholder, **không phải khuyến nghị chạy 30B/256k trên một GPU**.
- `configs/train-midtraining.yaml` trỏ vào **pilot chỉ 13 packs**, không phải corpus
  production. Tỷ lệ 20:10:0.75:0.75 chỉ minh họa theo mục tiêu dữ liệu ban đầu.

## Config đầy đủ để custom

`configs/train-midtraining.yaml` hiện liệt kê **toàn bộ 66 trường top-level** của
launcher, kể cả defaults, có comment theo nhóm. Các YAML tối giản cũ vẫn đọc được.
Các trường mới gồm Adam beta/eps, warmup initial LR, distributed optimizer,
recompute method/number of layers/modules, dropout, attention backend, CP communication,
MoE dispatcher/backend/grouped GEMM, communication overlap, data loader, checkpoint
retention/async save, timeout, TensorBoard/W&B và xử lý NaN/Inf.

Recipe base được lấy từ `nemotron_3_5_lightning_pretrain_config()` của checkout
Megatron-Bridge rồi thay bằng provider dựng từ `hf_config` local. Những giá trị có thể
ảnh hưởng run được ghi đè có chủ ý từ YAML (sequence length, TP/PP/CP/EP, MTP,
dispatcher/router, recompute, optimizer, scheduler, checkpoint và logger); các mặc
định model-specific còn lại của recipe NVIDIA được giữ lại. `assign()` sẽ báo lỗi nếu
Bridge checkout không có field được yêu cầu, thay vì âm thầm tạo field giả.

Để bung toàn bộ defaults của bất kỳ YAML riêng nào thành một file mới:

```bash
python -m midtraining_data.training export-config \
  --config configs/train-midtraining.yaml --output configs/my-training-expanded.yaml
```

Lệnh này chạy CPU, không cần tải model, đọc packed data hay import Bridge. Paths trong
file export là absolute để chuyển file sang thư mục khác không đổi ý nghĩa. Không ghi
đè file đã tồn tại. Khi chuyển máy cần chỉnh lại paths.

Một số giá trị được giữ làm ràng buộc của pipeline: BF16, microbatch=1, masked loss,
label shift/boundaries, CUDA graphs tắt, VPP tắt, native `torch_dist`, optimizer/RNG
checkpoint để resume. Kiến trúc Base và tokenizer/context length lấy từ HF config/data
manifest; không chỉnh context bằng cách sửa một con số rồi dùng lại pack cũ.
`hidden_dropout`, `attention_dropout`, `moe_grouped_gemm` để `null` sẽ giữ giá trị
provider của model. Các option flex/overlap/selective recompute cần dependency và
kiểm thử tương ứng trên cluster, chưa được xác nhận hoạt động bằng GPU test ở đây.

Đổi cấu hình sẽ làm report `--validated-plan` cũ hết hiệu lực: chạy lại full `plan`.
Run contract giữ kiểm tra nghiêm ngặt khi resume; không dùng việc export config để
thay optimizer, dữ liệu hay chính sách NaN giữa một run đang chạy.

## Bỏ batch khi loss/gradient bị NaN hoặc Inf

Đã nối trực tiếp cờ custom sẵn có trong `Megatron-Bridge`:

```yaml
skip_nonfinite_loss_and_grad: true
check_for_nan_in_loss: true
check_for_nan_in_grad: true
```

Hai cờ `check_*` là mong muốn cho chế độ dừng khi gặp NaN. Khi `skip_nonfinite...=true`,
recipe ép cả hai về `false` trong Bridge config thực tế để fatal check không dừng job
trước khi đến bước loại batch. Bridge cũng có cùng logic trong config finalization.
Cờ skip mặc định **false**, giữ hành vi của launcher trước thay đổi này; bật bằng `true`
trong YAML nếu muốn dùng cơ chế bạn đã custom.

Cơ chế hiện tại của Bridge:

1. Sau forward/backward, kiểm tra reported losses. Nếu toàn job không có loss, hoặc có
   loss `None`/NaN/Inf trên bất kỳ rank nào, bỏ global batch này.
2. Trước optimizer update, chuẩn bị gradient đúng một lần và kiểm tra gradient norm,
   gồm nhóm riêng như MTP nếu optimizer hỗ trợ `_compute_grad_norms_by_group`.
3. Đồng bộ quyết định giữa các rank; batch lỗi bị xóa gradient, không step optimizer
   và không step LR scheduler. Không thay NaN bằng 0 rồi tiếp tục update từ batch đó.
4. Batch đã được tiêu thụ; iteration/data cursor/RNG vẫn tiến, không tự đọc lại batch.
   Tổng số successful updates có thể ít hơn `train_iters`. Log có cảnh báo bỏ batch.

Đây là bỏ **toàn global batch/iteration**, không phải lọc riêng token hoặc sample gây
NaN. Không có giới hạn số batch bỏ liên tiếp trong custom guard hiện tại. Cờ này không
xử lý CUDA OOM, lỗi kernel hay lỗi NCCL và không áp dụng thành bộ lọc validation data.
Khi `freeze_router: true`, correction bias không tự cập nhật ngoài optimizer;
auxiliary loss và router z-loss vẫn giữ nguyên.

Test CPU đã chạy các function guard thật của checkout Bridge cho loss NaN/Inf/missing,
grad norm không hợp lệ, NaN/Inf ở nhóm MTP, và đường finite chỉ prepare/step một lần.
Distributed all-reduce và end-to-end GPU vẫn cần kiểm thử trên môi trường train.

## Router được train hoặc freeze thế nào?

Mặc định recipe kế thừa hành vi CPT của Lightning: `moe_router_force_load_balancing`
được expose riêng và mặc định `false`, còn router parameters, expert correction bias,
auxiliary/z loss và bias update rate vẫn giữ theo provider/checkpoint. Đây là lựa chọn
chính cho mid-training vì representations và phân bố chuyên môn của experts sẽ tiếp tục
thay đổi.

Đặt `freeze_router: true` chỉ khi muốn chạy ablation ổn định routing. Khi đó
`router.py` dùng pre-wrap hook trước DDP/optimizer:

Tìm theo kiểu `Router` của MCore, đặt `requires_grad=False` cho mọi parameter trong
router. Optimizer bỏ qua các parameter
này nên weight decay cũng không làm chúng thay đổi. Hook bao gồm router trong MTP,
kể cả trường hợp repeated head dùng chung module.

`expert_bias` là buffer dùng để điều chỉnh chọn expert, có thể cập nhật ngoài gradient.
Code giữ nguyên giá trị từ checkpoint và đặt `frozen_expert_bias=True`, nên buffer này
không bị cập nhật ở bước finalize gradient. Shared-expert gate không bị freeze.
Load-balancing auxiliary loss và router z-loss vẫn được tính như provider/checkpoint
đã cấu hình; chúng vẫn có thể truyền gradient về backbone, chỉ không cập nhật router
parameters vì các parameter đó đã `requires_grad=False`.
Không dùng `no_grad()` cho forward router: gradient từ LM/MTP vẫn đi xuyên router về
hidden states của backbone. Routing của một token vẫn có thể thay đổi khi backbone học;
điều được giữ cố định là tham số và correction bias của router.

## Đầu vào và loss

Mọi nguồn phải qua data prep trước, có `manifest.json`, `run.json`, receipts, frozen
tokenizer và packed Parquet. Một run yêu cầu cùng tokenizer, cùng context length và cùng packed alignment:
replay CPT, long-context, agent messages, Issue–PR, repository, diff, Build/CI logs
đều trở thành cùng ba cột `input_ids`, `loss_mask`, `seq_start_id`.

Train không suy đoán lại spans, không tokenize lại văn bản, không tự sửa mask:

- Raw CPT/replay: mask theo policy raw text của prep.
- Agent traces: chỉ target assistant đã chọn trong prep.
- Issue/repository/diff: target theo auxiliary sidecar khi prep.
- Build/CI logs: target theo `all_text` hoặc `explicit_spans` đã chọn khi prep;
  semantic policy cho dữ liệu thật sẽ hoàn thiện sau.

Bridge collator xử lý shift **riêng từng document**, cu_seqlens, position reset và padding.
Packed mask đã label-aligned; custom code không shift mask lần nữa. Attention/SSM
nhận packed boundaries và padding mask. Loss chỉ chuẩn hóa trên target được supervise
(`calculate_per_token_loss=True`, `average_in_collective=False`), không chia cho padding.
Microbatch luôn bằng 1 **pack**; global batch là số packs của một optimizer step.
MTP dùng implementation masking/boundary của Bridge/MCore hiện tại.

Alignment cần `lcm(2*CP nếu CP>1, CP*TP nếu SP bật)`. Nếu pack chưa đáp ứng,
preflight từ chối; phải chạy lại prep với alignment phù hợp. Pack alignment lớn hơn
vẫn dùng được nếu chia hết cho alignment yêu cầu.

## Trộn nguồn và resume

`weight` là tỷ lệ **input tokens không gồm padding**, không phải tỷ lệ packs hay
supervised tokens. Với nguồn i, sampling probability tỷ lệ với
`weight_i / mean_input_tokens_per_pack_i`. Lấy mẫu có hoàn lại, tỷ lệ đúng theo kỳ vọng;
nguồn nhỏ có thể bị lặp nhiều lần. Plan báo cả estimated input/supervised tokens và
fixed token slots; đây không phải cam kết số token duy nhất.

Mỗi global sample index xác định source/row bằng hash(seed, split, index). Không có
RNG dataset phụ thuộc worker; Bridge phục hồi `consumed_train_samples` từ checkpoint.
Resume giữ cùng topology, seed, blend, data fingerprint, tokenizer, training code,
versions, optimizer và toàn bộ schedule. Native optimizer/RNG/scheduler state được load.
`training-contract.json` kiểm tra các điều kiện này và lock chống hai job ghi cùng run.
Không hỗ trợ elastic resize hoặc đổi lịch LR giữa chừng trong phiên bản này.

Chỉ source có split `valid` được dùng cho validation; phải bật `eval_iters>0` tương ứng.
Không dùng train làm validation và không tiêu thụ split `test`. Nguồn rỗng bị từ chối.
Train/valid cần được chia và decontaminate ở upstream data prep.

## Môi trường

CPU `plan` dùng môi trường data prep hiện tại. GPU training cần Linux/NVIDIA và môi
trường **của chính checkout Megatron-Bridge này**, Python 3.12, MCore submodule tương ứng,
Transformer Engine, CUDA/NCCL, các kernel SSM/Mamba của Nemotron, PyArrow và dependencies
data prep. Dùng hướng dẫn/container ở `Megatron-Bridge/docker/README.md` và extra `ssm`
của Bridge; không cài đè PyTorch/CUDA bằng môi trường CPU của Mac.

Đảm bảo checkout Bridge/MCore này được import thay vì một wheel Bridge cũ: packed
Parquet, hybrid packing, MTP và freeze expert-bias phụ thuộc API hiện tại. Mọi node
phải dùng cùng code/env và nhìn thấy data, tokenizer, Base checkpoint và output qua
cùng đường dẫn shared filesystem. Không hardcode tài khoản Modal hoặc thông tin cluster.

Từ thư mục `Mid-training/Code`, trong môi trường đã có dependencies:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m midtraining_data.training --help
```

Không thêm dependencies mới vào pyproject. Có thể `pip install -e . --no-deps` sau khi
đã chuẩn bị dependencies; dùng `python -m ...` nên không cần entrypoint mới.

## Chuẩn bị Base và preflight

Có checkpoint Base local rồi thì đặt `pretrained_checkpoint` vào YAML. Có thể tải bằng
lệnh dưới (tải toàn bộ weights, không tự chạy khi gọi plan):

```bash
python -m midtraining_data.training download-base \
  --output ../Data/checkpoints/lightning35-base
```

Nếu dùng native Bridge checkpoint, đặt `pretrained_checkpoint` vào checkpoint đó và
`hf_config` vào snapshot HF chứa config kiến trúc Base tương ứng. Không fallback sang
random initialization khi Base thiếu hoặc các shard weights chưa tải đủ.

Sửa `configs/train-midtraining.yaml` cho corpus và topology thật. Mọi path trong YAML
resolve tương đối với **thư mục chứa YAML**, không phụ thuộc working directory.
Ví dụ preflight sau đọc WORLD_SIZE bạn định dùng, không giả định số GPU/node:

```bash
export WORLD_SIZE=80  # ví dụ; thay bằng tổng GPU thực tế của bạn
# Sửa parallel và global_batch_size trong YAML trước: GBS phải chia hết cho
# WORLD_SIZE / (TP * PP * CP). YAML mặc định GBS=64 và TP=PP=CP=1
# sẽ chủ động báo lỗi với WORLD_SIZE=80; đây là placeholder chờ bạn sizing.
python -m midtraining_data.training plan \
  --config configs/train-midtraining.yaml --world-size "$WORLD_SIZE" \
  --report ../Data/reports/training-plan.json
```

Full plan kiểm tra checksum shards/sidecars, masks, boundaries, số liệu, tokenizer và
alignment trên CPU. `--metadata-only` chỉ xem nhanh và không thay full validation.
Plan không instantiate GPU model và không chứng minh cấu hình vừa VRAM.

Khi dùng `--validated-plan`, run kiểm tra lại catalog/config và inventory size/mtime
của dữ liệu bất biến để tránh quét hàng tỷ tokens lúc GPU đang chờ. Tạo report trên
shared filesystem sau khi chuyển dữ liệu lên cluster. Có thay đổi file thì chạy lại
full plan. Cache này không phát hiện việc cố tình sửa nội dung rồi giữ nguyên size/mtime.
Không cung cấp report thì rank 0 tự full validation khi startup; có thể rất lâu.

## Launch trên nhiều nodes

Chạy lệnh sau **một lần trên mỗi node**, bằng scheduler của bạn. Các biến do cluster
cấp, không có sizing bắt buộc trong code:

```bash
export TRAIN_CONFIG="$PWD/configs/train-midtraining.yaml"
export NNODES=10
export GPUS_PER_NODE=8              # ví dụ, sửa theo node thật
export NODE_RANK=0                  # khác nhau: 0 .. NNODES-1
export MASTER_ADDR="rank0-hostname" # cùng giá trị trên các node
export MASTER_PORT=29500
export TRAIN_PYTHON=python          # Python của môi trường Bridge CUDA
bash scripts/train.sh --validated-plan ../Data/reports/training-plan.json
```

Resume giữ YAML và output cũ:

```bash
bash scripts/train.sh --resume --validated-plan ../Data/reports/training-plan.json
```

Checkpoint native ở `output/checkpoints/`, TensorBoard ở `output/tensorboard/`.
Không tự export HF mỗi lần save để tránh chi phí; dùng công cụ conversion của Bridge
khi cần export model. Freeze router không loại bỏ router khỏi model/checkpoint.

## Smoke test GPU (chưa thực thi trong lượt này)

`configs/train-tiny-smoke.yaml` là GPT nhỏ random init, dùng cùng packed pilot 8k.
Nó chỉ kiểm tra integration loading/forward/backward/checkpoint/resume, **không** chứng
minh kernel Nemotron-H/MTP, CP/EP hoặc topology B200 production hoạt động.
Trong môi trường Bridge GPU, từ `Mid-training/Code`:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m midtraining_data.training run --config configs/train-tiny-smoke.yaml --stop-after 2
python -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m midtraining_data.training run --config configs/train-tiny-smoke.yaml --resume
```

`--stop-after` dùng exit interval của Bridge (dừng ở bội số iteration), không thay
`train_iters`, do đó checkpoint bước 2 vẫn nằm trên schedule tổng 4 bước. Không ghi đè
run cũ: dùng output mới nếu muốn chạy smoke lại từ đầu.

## Kiểm chứng và giới hạn

Đã kiểm thử CPU: sampling tỷ lệ token + resume index, mask passthrough, actual Bridge
packed dataset constructors/Parquet reader/collator, actual MCore expert-bias update skip, router gradients/optimizer,
checkpoint guards, API field compatibility và preflight trên packed pilot thật.
Các test extract phương thức upstream dùng logic thật nhưng không import toàn bộ CUDA
stack; không thay thế end-to-end GPU test.

Chưa chạy full Base, smoke GPU, native checkpoint resume trên GPU, hoặc distributed
10-node B200. CUDA graphs, FP8, VPP và elastic resume chưa hỗ trợ ở bản này. Flex dispatcher
và throughput tuning là option tùy chọn trong YAML, mặc định chưa bật. Người dùng tự sizing; cần test ngắn trên topology thật trước
run dài. Không tạo job trả phí hoặc launch full training trong lượt triển khai này.
