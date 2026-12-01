# Anchor-Forcing + Elastic Compositional Entity Sink (Unified Repo)

Repository này gom **toàn bộ codebase baseline `Anchor-Forcing`** (giữ nguyên 100%, không chỉnh sửa bất kỳ file gốc nào) và **toàn bộ code mới của Paper 2** vào **duy nhất 1 thư mục con [`entity_sink/`](entity_sink/)** để bạn có thể đổi tên sau này, push lên GitHub một lần (~1 MB), rồi clone về chạy cả **Baseline** lẫn **Entity Sink** trên Kaggle / Colab / Molab hoặc local.

## Cấu trúc thư mục

```text
.
├── configs/                 # [Baseline] Config gốc của Anchor-Forcing (giữ nguyên)
├── inference/               # [Baseline] Script inference gốc (giữ nguyên)
├── model/                   # [Baseline] Loss / model wrappers gốc (giữ nguyên)
├── pipeline/                # [Baseline] InteractiveCausalInferencePipeline gốc (giữ nguyên)
├── trainer/                 # [Baseline] Training pipeline gốc (giữ nguyên)
├── utils/                   # [Baseline] Dataset, memory, Wan wrappers gốc (giữ nguyên)
├── wan/                     # [Baseline] Wan2.1 backbone & RoPE/attention gốc (giữ nguyên)
├── train.py / train.sh      # [Baseline] Script train gốc (giữ nguyên)
├── README_BASELINE.md       # [Baseline] README gốc của Anchor-Forcing
├── .gitignore               # Bỏ qua weights (.pt/.pth), video (.mp4), outputs
│
└── entity_sink/             # [CODE MỚI — gói gọn 100% trong 1 thư mục duy nhất]
    ├── __init__.py
    ├── config.py            # Cấu hình iso-budget (B_ent, B_dorm, M_min, M_max, slots)
    ├── rope_ragged.py       # Pre-RoPE 3D Ragged RoPE tương thích Wan2.1
    ├── text_entities.py     # Trích noun-chunks + umT5-SPAcY alignment + coreference
    ├── entity_bank.py       # Routing 3 nhánh (R_e, S_e, A_e) + LRU dormant buffer
    ├── af_patch.py          # Non-invasive runtime hooks & EntitySinkRunner
    ├── loader.py            # Low-RAM T5 loader, T4 FP16 SDPA fallback, run_baseline_interactive
    ├── run_interactive.py   # CLI thống nhất chạy được cả --mode entity_sink và --mode baseline
    ├── evaluate_interactive.py # Đánh giá 9 metrics (7 VBench + CLIP + Transition) + so sánh baseline
    ├── build_notebooks.py   # Sinh 3 notebooks clone từ 1 GitHub repo duy nhất
    ├── configs/
    │   └── entity_sink_interactive.yaml
    ├── notebooks/
    │   ├── kaggle_5samples.ipynb
    │   ├── colab_5samples.ipynb
    │   └── molab_5samples.ipynb
    └── tests/
        └── test_entity_sink.py
```

## 1. Push lên GitHub (chỉ ~1 MB, không chứa checkpoint nặng)

```bash
cd anchor_forcing_entity_sink
git init
git add .
git commit -m "Add intact Anchor-Forcing baseline with isolated entity_sink package"
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPO_NAME>.git
git push -u origin main
```

Sau khi push xong, mở 1 trong 3 notebook trong `entity_sink/notebooks/` (`kaggle_5samples.ipynb`, `colab_5samples.ipynb`, `molab_5samples.ipynb`), dán link GitHub vào biến `REPO_GITHUB_URL` ở **Cell 0** và bấm Run All.

## 2. Chạy CLI (hoặc chạy trực tiếp trong repo đã clone)

Đảm bảo bạn đã tải checkpoint (`wan_models/Wan2.1-T2V-1.3B`, `ckpt/base.pt`, `ckpt/final.pt`):

- **Chạy Entity Sink (5 mẫu interactive đầu tiên):**
```bash
python -m entity_sink.run_interactive --mode entity_sink --start_idx 0 --end_idx 5 --run_eval
```

- **Chạy Baseline `Anchor-Forcing` trên đúng 5 mẫu & seed đó (cùng loader an toàn cho T4/30GB RAM):**
```bash
python -m entity_sink.run_interactive --mode baseline --start_idx 0 --end_idx 5 --run_eval
```

- **Hoặc chạy script baseline gốc trực tiếp (không qua `entity_sink`):**
```bash
python inference/interactive_inference.py --config_path configs/interactive_inference.yaml
```

- **Chạy lại phần chấm điểm & xuất CSV + ZIP bất kỳ lúc nào:**
```bash
python -m entity_sink.evaluate_interactive --video_dir outputs_entity_sink_5samples/Anchor-Forcing-EntitySink/videos
```

## 3. Chạy CPU Unit Tests

```bash
python -m unittest discover -s entity_sink/tests -v
```
