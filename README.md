# Nemotron 3.5 Lightning — Mid-training & MTP Healing

Mã nguồn tạo dữ liệu, data prep/packing và mid-training từ **Nemotron 3.5 Lightning 30B-A3B-Base-BF16**, kèm code MTP healing riêng cho model post-trained.

- `Mid-training/Code/`: pipeline tạo dữ liệu, tokenization/loss masking/packing, recipe và launcher mid-training.
- `Mid-training/DATA_GENERATION_PLAN.md`: thiết kế pipeline tạo dữ liệu.
- `training.py`: entry point **MTP healing**, offline, cấu hình theo file training Super đã được chuyển sang Lightning; ví dụ 2 node × 8 B200.
- `Megatron-Bridge/`: toàn bộ mã nguồn Bridge, bao gồm recipe Lightning, hướng dẫn và các thay đổi training loop local.
- `Nemotron/`: toàn bộ mã nguồn Nemotron, kèm các script xử lý dữ liệu và recipe CPT local.
- `mtp-healing-lightning.patch`: patch của phần healing đã tạo trước `training.py`; không đại diện cho tất cả thay đổi trong snapshot này.
- `SOURCE_SNAPSHOT.json`: upstream URL và commit gốc của từng repo.

## Clone

```bash
git clone --recurse-submodules https://github.com/RcyuH/Nemotron3.5-Lightning.git
cd Nemotron3.5-Lightning
```

Megatron-Core được giữ dưới dạng submodule, pin đúng commit của workspace. Nếu đã clone không có submodule:

```bash
git submodule update --init --recursive
```

## Mid-training từ Base

Đọc [hướng dẫn training](Mid-training/Code/TRAINING.md),
[hướng dẫn data prep/packing](Mid-training/Code/DATA_PREP.md) và
[hướng dẫn tạo dữ liệu](Mid-training/Code/README.md).

- Config đầy đủ: [train-midtraining.yaml](Mid-training/Code/configs/train-midtraining.yaml).
- Entrypoint: `python -m midtraining_data.training`.
- Launcher distributed: `Mid-training/Code/scripts/train.sh`.
- Freeze router mặc định, gồm MTP router và expert correction bias.
- `skip_nonfinite_loss_and_grad: true` bật guard bỏ batch NaN/Inf đã custom trong Bridge.
- TP/PP/CP/EP do người dùng sizing; các giá trị trong YAML chỉ là cấu hình tham khảo.

Trong môi trường đã có dependencies của data prep, từ thư mục `Mid-training/Code`:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m midtraining_data.prep --help
python -m midtraining_data.training --help
python -m midtraining_data.training export-config \
  --config configs/train-midtraining.yaml --output configs/my-training.yaml
```

Training thực tế cần môi trường Linux/NVIDIA CUDA của checkout Bridge và MCore đi kèm.
Các config pilot tham chiếu `Mid-training/Data/`; **dữ liệu này không được upload**.
Bạn cần tạo/tải dữ liệu và sửa paths, checkpoint, batch, parallelism trước khi chạy.
Lịch sử vận hành trong README của pipeline có ví dụ paths/profile máy cũ; điều chỉnh
cho môi trường của bạn. Không có credential, dataset, checkpoint hoặc venv đi kèm.

Kiểm thử CPU gần nhất: 52 tests passed cho training/data prep/storage, gồm tokenizer
thật và các guard của Bridge. Chưa xác nhận GPU training hoặc multi-node B200.

## MTP healing cho model post-trained

Dùng môi trường CUDA/NeMo đã chuẩn bị, cài Bridge trong `Megatron-Bridge/` và dùng Core đi kèm. `training.py` cần các API native của checkout này.

```bash
python training.py --help
```

Xem [hướng dẫn healing](Megatron-Bridge/examples/models/nemotron/nemotron_3/lightning/MTP_HEALING.vi.md) để biết định dạng dữ liệu và cơ chế freeze. Hướng dẫn đó mô tả entry point riêng `mtp_healing.py`; `training.py` giữ mặc định theo file mẫu: 8K, 7 bước MTP lặp, loss weight 1.0, LR 1e-5, GBS 64, không packing, 2 epoch-equivalents.

Checkpoint và dữ liệu training không nằm trong repository. Code đã được kiểm tra CPU/lint cục bộ; chưa xác nhận training end-to-end trên B200.

## Nguồn và giấy phép

Đây là snapshot nội dung working tree, không nhập toàn bộ Git history upstream. Các LICENSE và thông báo bản quyền upstream được giữ nguyên trong từng thư mục. Repo gồm cả thay đổi local đã có trước phần MTP healing.
