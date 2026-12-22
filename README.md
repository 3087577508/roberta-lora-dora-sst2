# Does LoRA need the same rank in every layer?

[Research report](REPORT.pdf) · [Read online](REPORT.md) · [Executed notebook](Study.ipynb) · [Research log](RESEARCH.md) · [Verification](AUDIT.md)

**RoBERTa-base on SST-2 · 4 methods · 2 measured budgets · 3 paired seeds**

Moving rank to later layers improved accuracy by **one correct prediction per seed on average** at each budget. The direction varied across seeds. DoRA had the highest mean accuracy and positive-class F1, at roughly 0.177 GiB more allocated GPU memory than uniform LoRA. This scaled replication tests the direction of a published comparison on a smaller model and a different task.

**How robust is that ordering?** For the fixed trained models, the low-budget DoRA advantage was +0.191 percentage points with a paired sentence bootstrap interval of −0.153 to +0.535. Early-heavy and late-heavy LoRA tied on mean accuracy despite assigning 59.0% and 13.2% of their squared weight changes to the first six layers. See [uncertainty estimates](results/full/sensitivity.csv) and [measured updates](results/full/depth.png).

![Held-out accuracy by measured trainable parameter count](results/full/accuracy.png)

| Adapter | 294,912 weights | 589,824 weights | Low / high F1 |
|---|---:|---:|---:|
| Uniform LoRA | 93.387 ± 0.239 | 93.387 ± 0.403 | 93.523 / 93.533 |
| Early-heavy LoRA | 93.502 ± 0.175 | 93.349 ± 0.397 | 93.628 / 93.503 |
| Late-heavy LoRA | 93.502 ± 0.132 | 93.502 ± 0.175 | 93.643 / 93.642 |
| DoRA | **93.578 ± 0.229** | **93.616 ± 0.175** | **93.704 / 93.757** |

Accuracy is mean ± sample SD in percent. F1 values are means in percent. The shared classifier adds 592,130 trainable weights to each adapter. Horizontal marker offsets distinguish seeds at the same measured count. The [summary CSV](results/full/summary.csv) retains full precision and resource statistics.

## Verify in one command

Clone the repository, enter the directory and use Python 3.12. The first check uses the standard library only. It needs no GPU, checkpoints, downloads or third-party packages.

~~~powershell
git clone https://github.com/3087577508/roberta-lora-dora-sst2.git
cd roberta-lora-dora-sst2
python check_results.py
~~~

Expected coverage is 24 runs, 136,440 updates, 20,928 predictions, 8 summaries and 36 paired contrasts. The checker checks the training and guard digests, expected ranks and alpha for every projection, gradient logs, corrected and lost decisions, row alignment, checkpoint identity against the selection manifest, tuning choices and metrics. It does not load weights or rerun inference.

## Rebuild plots or run the notebook on CPU

These commands use Windows PowerShell from the repository root. On Linux or macOS use python3.12 and .venv/bin/python in place of the Windows interpreter.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python.exe analyze.py
.\.venv\Scripts\python.exe sensitivity.py
.\.venv\Scripts\python.exe depth.py
.\.venv\Scripts\python.exe -m unittest -v test_study
.\.venv\Scripts\python.exe check_results.py
.\.venv\Scripts\python.exe publish.py
~~~

Open [Study.ipynb](Study.ipynb) with the .venv kernel in a Jupyter-compatible editor and run all cells. The notebook checks split IDs, gradient logs, budgets and learning curves, then reproduces the headline tables and disagreement analysis. The PDF builder reads REPORT.md and embeds vector figures. Its prose describes the archived study. Update the narrative separately for a new experiment.

## Reproduce all training from scratch

Use Python 3.12 x64 on Windows, a single BF16-capable NVIDIA GPU, a CUDA 12.6 compatible driver, AC power and internet access for public downloads. The tested laptop had an RTX 3070 Laptop with 8 GiB VRAM, a Ryzen 9 5900HS, 15.4 GiB visible RAM and driver 581.80. The measured sum of training segments was 3.194 hours. Allow extra time for installation, data access and evaluation.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe replicate.py --stage smoke
.\.venv\Scripts\python.exe replicate.py --stage pilot
.\.venv\Scripts\python.exe replicate.py --stage full
~~~

Each stage includes earlier checks. Completed runs are verified and skipped. **Use replicate.py for a fresh run.** It creates a separate replication/ workspace with pinned code and inputs, so published CSVs never count as new runs. The smoke stage checks all eight configurations and restores an interrupted update. The pilot uses 2,000 train and 500 tuning examples. Full executes 24 fits, writes the selection lock, scores the reserved split and runs both verification scripts. Compare replication/results/full/summary.csv with the [published summary](results/full/summary.csv). Different hardware and kernels may produce small differences.

Repeat the same command to resume interrupted work. The runner keeps two rolling snapshots plus best.pt and saves every 50 steps and each epoch. It restores trainable weights, optimizer, schedule, step, history and CPU/CUDA RNG. Changes to copied sources require a separate clean workspace. Inspect any replication/results/STOP marker and resolve its cause before archiving it. For transient RAM pressure only, run the copied resume.py from inside replication/ using the same environment. Do not run concurrent jobs there.

## Protocol

| Component | Setting |
|---|---|
| Inputs | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) and [nyu-mll/glue, SST-2](https://huggingface.co/datasets/nyu-mll/glue/viewer/sst2). [Immutable revisions](assets/revisions.json) |
| Split | Seed 42, stratified 60,614 train / 6,735 tune after 71 same-label swaps to remove duplicate strings. Development set of 872 held out for locked scoring |
| Paired seeds | 42, 123, 2026. Same initial classifier and shuffled example order per seed |
| Targets | Query and value projections in all 12 encoder layers. Original encoder frozen |
| Ranks | Uniform 8 or 16. Early 12/4 or 24/8 by half. Late reverses early. DoRA alternates 7/8 or 15/16 by layer |
| Optimization | Fused AdamW, peak LR 0.0002, 6% warmup, linear decay, matrix weight decay 0.01, clip norm 1, adapter dropout 0.05, alpha/r = 2 |
| Batching | Dynamic padding, maximum 128 tokens, BF16 autocast, FP32 weights. Batch 32 with six final examples per epoch. Smaller microbatches must divide 32 |
| Selection | Earliest maximum tuning accuracy over 3 epochs, 5,685 updates per arm. Positive F1 is secondary |
| Software | Python 3.12.10, torch 2.7.1+cu126, Transformers 4.55.4, PEFT 0.17.1. [Environment lock](environment.lock) |

## Additional checks

- [depth.py](depth.py) summarizes the 432 projection records in [layer_updates.csv](results/full/layer_updates.csv) on CPU. After a fresh full replication or in the complete archive, pass --extract to compute them directly from the 18 LoRA checkpoints. Each tensor pair is checked using both the dense update and a trace identity.
- [sensitivity.py](sensitivity.py) recomputes paired sentence intervals, high-minus-low interactions, leave-one-seed-out estimates and [paired costs](results/full/paired_cost.csv). The same sampled IDs are used for all 24 fits. All comparisons are exploratory.
- [test_study.py](test_study.py) exercises validation failures on in-memory copies and checks the new analyses. [Input checksums](assets/checksums.json) protect cached and downloaded model and dataset files. Do not edit run.py or guard.py when checking archived runs. Their recorded digests identify the original code.
- The public export can verify consistency among logged predictions, labels and selected checkpoint IDs. It cannot independently authenticate the source labels or rerun the original models without the pinned inputs and saved tensors. Full inference and the gradient checks run during a new replication.

## Inspect the evidence

- [Training histories and per-run files](results/full/) include classifier and order hashes, tensor counts, gradient norms, losses and probabilities. The public export uses SST-2 row IDs, labels and precomputed cue flags. Raw datasets, private system logs, downloaded weights and training checkpoints stay outside Git. Full reruns regenerate the original text-based screens and checkpoints.
- [Seed differences](results/full/paired_pp.csv), [decision changes](results/full/decision_changes.csv) and [disagreements](results/full/disagreements.csv) connect aggregate scores to individual errors. Positive differences favor the first method.
- [Timing](results/full/seconds.png) and [peak memory](results/full/peak_GiB.png) describe this machine. Cooling pauses affected earlier runs and host memory pressure varied. Avoid interpreting lower times at the higher budget as a causal speedup.
- [Research notes](RESEARCH.md) trace the design, corrections, limitations and code paths. [Report references](REPORT.md#6-references) credit the papers, data and implementation.

The local submission ZIP additionally includes the selected adapter and head tensors. In that archive, prepare.py --locked restores source files for verify.py. For a Git clone, use check_results.py or run a fresh replication.
