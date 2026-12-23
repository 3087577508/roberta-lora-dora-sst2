# LoRA and DoRA on SST-2 with RoBERTa-base

This project tests whether giving early or late encoder layers more LoRA rank improves sentiment classification under a fixed parameter budget. We compared three LoRA rank schedules with DoRA across two adapter budgets and three paired seeds, for 24 runs.

## Results

The table shows mean accuracy across three seeds on the 872 held-out SST-2 development sentences.

| Method | 294,912 parameters | 589,824 parameters |
| --- | ---: | ---: |
| Uniform LoRA | 93.39% | 93.39% |
| Early-heavy LoRA | 93.50% | 93.35% |
| Late-heavy LoRA | 93.50% | 93.50% |
| DoRA | **93.58%** | **93.62%** |

DoRA had the highest mean accuracy at both budgets. Neither uneven LoRA schedule consistently beat uniform LoRA across seeds.

[Executed notebook](Study.ipynb) | [Accuracy, F1 and resource use](results/full/summary.csv) | [Per-run results](results/full/metrics.csv)

## Get started

Use Python 3.12 and Git. Run these commands in PowerShell on Windows.

```powershell
git clone https://github.com/3087577508/roberta-lora-dora-sst2.git
Set-Location roberta-lora-dora-sst2
python -m venv .venv
.\.venv\Scripts\python.exe check_results.py
```

The check verifies the saved results using only the Python standard library. It runs on CPU without downloading the model or retraining.

To run the notebook on CPU, install the analysis dependencies and select the `.venv` kernel in your Jupyter editor.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
```

## Run the experiments

For training, use a BF16-capable NVIDIA GPU, a CUDA 12.6-compatible driver and an internet connection for the initial downloads. Keep laptops plugged in. From the repository root, install the pinned training environment and check GPU access.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

The GPU check should print your GPU name and `True`. Choose a stage below. Each stage includes the earlier checks, so you can run `full` directly.

```powershell
# Check all eight configurations and checkpoint recovery
.\.venv\Scripts\python.exe replicate.py --stage smoke

# Try all four methods on 2,000 training examples each
.\.venv\Scripts\python.exe replicate.py --stage pilot

# Train and evaluate all 24 runs, then verify the results
.\.venv\Scripts\python.exe replicate.py --stage full
```

New runs use a separate `replication/` directory. Compare `replication/results/full/summary.csv` with the [saved summary](results/full/summary.csv). To resume, repeat the same command. If `replication/results/STOP` exists, read it and resolve the reported issue before moving the marker aside.

## Experiment settings

| Component | Setting |
| --- | --- |
| Dataset | [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue/viewer/sst2) with 60,614 training examples, 6,735 for checkpoint selection and 872 for final evaluation |
| Model | [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) with a frozen encoder, adapters on all 24 query and value projections and a trainable classification head |
| Training | 3 epochs, effective batch size 32, up to 128 tokens, AdamW, peak learning rate 0.0002, 6% warmup and linear decay |
| Adapters | Dropout 0.05, alpha/rank = 2. The budgets exclude the shared 592,130-parameter classifier. |
| Seeds | 42, 123 and 2026 |
| Hardware | RTX 3070 Laptop GPU (8 GiB), Ryzen 9 5900HS and 15.4 GiB of system RAM. The 24 runs took about 3.2 hours of recorded training time. |
