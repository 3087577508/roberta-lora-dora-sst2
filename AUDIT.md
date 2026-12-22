# Implementation and protocol audit

The scope is Idea 1 on pages 2–3, with the common recording rules on page 1 of the supplied eleven-page project brief.

| Requirement | Implementation and evidence |
|---|---|
| Published comparison | Scaled replication. The 8 GiB laptop cannot hold the ordinary seven-billion-parameter BF16 weights alone. Compare direction with [Liu et al., Table 15](https://arxiv.org/pdf/2402.09353#page=22). PIQA rank 32 scores were 80.7% for LoRA and 83.4% for DoRA. |
| Hardware | Ryzen 9 5900HS, eight cores, sixteen threads, 15.4 GiB visible RAM, initially 132.3 GiB free disk. RTX 3070 Laptop 8 GiB, driver 581.80 reporting CUDA 13.0 support. PyTorch 2.7.1+cu126 executed CUDA BF16 forward and backward passes. |
| Versions | Replaced floating Hub references with immutable commits in assets/revisions.json. Input and source fingerprints are stored in config.json. Replaced the unavailable py -3.11 launcher dependency. environment.lock records the tested environment. |
| Baseline and split | RoBERTa-base with a fresh two-class head. The inherited stratification shared 71 exact texts. The replacement swaps 71 rows in each partition, preserving 33,812 positive and 26,802 negative training rows and 3,757 positive and 2,978 negative tuning rows. Disjoint normalized texts, repeated split equality and row coverage are asserted. Related SST fragments may still share context. |
| Extension | All 12 layers target query and value. Low ranks are 8, 12 then 4, 4 then 12, and alternating 7/8. High ranks are 16, 24 then 8, 8 then 24 and alternating 15/16. Alpha is twice each rank. PEFT adapter dropout is 0.05 throughout. |
| Counts | Each rank unit contributes 1,536 weights per projection. DoRA adds 24 × 768 magnitudes and removes 12 rank units. All eight configurations passed actual parameter counts of 294,912 or 589,824 plus 592,130 head parameters. Optional same-rank DoRA is outside the 24 matched runs. |
| Gradients | The old code checked trainability flags only. Each smoke run records every trainable tensor, shape-derived count, gradient norm, rank and alpha in gradients.csv. Every frozen tensor must have no gradient. Delayed checking allows the zero-initialized B matrices to update first. |
| Recovery | Replaced epoch-only Trainer saves with atomic rolling snapshots every 50 steps and at epoch ends. Smoke runs zero the trainable tensors after step 3, recreate optimizer and schedule, reload, assert exact weight equality and populated optimizer state, then complete step 4. No forced reboot test. |
| Pilot | Four low-budget runs, 2,000 training and 500 tuning examples. The corrected protocol used 3.97–6.58 seconds per arm, 304–504 examples/s and 1.18–1.33 GiB allocated. Extrapolation from the 63-step runs to six 5,685-step runs per method yielded 2.89 hours before sustained-load cooling. Pilot scores are excluded from inference. |
| Fairness | One fixed recipe, three tuning evaluations per run, earliest accuracy maximum, shared seeds and order hashes, effective batch 32. Changed microbatch 8 × 4 to 32 × 1 before comparisons. Each final batch uses all six remaining examples. |
| Isolation | The reserved development file is fetched after the 24-run lock. The inherited CPU results and the interrupted preflight comparison are excluded. |
| Analysis | analyze.py checks paired seeds and recomputes metrics from aligned example IDs, sentences and labels. It retains all seed contrasts, budget changes, timing, memory, class errors and cue subsets. Cue matches require contextual interpretation. |


## Final acceptance checks

| Deliverable or control | Verified outcome |
|---|---|
| Study 1 | Nine low-budget LoRA runs, reused in Study 2. See results/full/metrics.csv. |
| Study 2 | All 24 unique combinations completed 5,685 updates each. The grid comprises 4 methods, 2 counts and 3 seeds. All 72 tuning evaluations are present. Epoch 3 won every selection. |
| Data isolation | All selected weight hashes in locked.json match best.pt. All prediction rows match the 872 reserved inputs. Zero exact sentence overlap with the official training partition. |
| Reproducibility | Three distinct classifier hashes and three order hashes. Each matched across all eight arms for its seed. The first 2,300 logged steps of uniform-8-42 exactly matched a separate run before the cooling policy change. |
| Recovery | Four real resumptions. A power transition interrupted late-8-2026 at step 3,250. Temperature polling ended during dora-8-2026 at step 5,500. Low free RAM interrupted dora-16-123 at 1,900 and early-16-2026 at 2,000. All histories are continuous. The original guard and pre-change manifests are retained. Only the monitor digest changed. |
| Metrics | verify.py checked all 136,440 updates, 20,928 predictions, probabilities, accuracy and F1 against source rows. See results/full/verification.csv. Mean, sample SD, paired differences, cost and budget changes have separate CSV files. |
| Figures | Ten charts in vector PDF and 350 dpi PNG. Accuracy uses measured trainable counts and individual seed markers. Both budgets have tuning and training curves. |
| Errors | 45 distinct sentences had at least one within-seed disagreement. The report interprets five cases and compares both cue screens. See disagreements.csv, examples.csv and slices.csv. |
| Written deliverables | The eight-page course submission is distributed separately. Study.ipynb was executed in the project environment with all eight code cells successful. Source, launcher, README, dependency lock and immutable revisions are included. |
| Scope and limitations | The scaled alternative was used. The optional unmatched DoRA diagnostic was omitted. Time comparisons are observational because monitoring changed and memory pressure varied. The reserved scores were never used for selection. |


## Additional evidence after review

- The report adds an independent analysis of 18 selected LoRA models, with 432 per-projection squared norms checked by two equivalent calculations. The raw derived measurements and each run's early-layer fraction are saved in layer_updates.csv and depth_by_seed.csv.
- Paired sentence resampling, leave-one-seed-out checks, budget interactions and uninterrupted-pair timing are in sensitivity.csv and paired_cost.csv. They condition on the locked predictions.
- The original run.py and final guard.py hashes remain unchanged. After training, prepare.py and evaluate.py gained checks for cached asset identity and complete selection before development access. These checks were also applied to the original local assets.
- Nine automated tests exercise tensor validation, prediction consistency, incomplete selections and post hoc calculations. The public checker validates the reported tensor records rather than recomputing gradients.

## Four-task submission check

| Course requirement | Main report evidence |
|---|---|
| Task 1. Question, literature, quantitative baseline and scaled replication | Pages 1–2, 4 and 7. Uniform rank 8 scored 93.387% mean accuracy. The DoRA comparison tests the direction of Table 15 at smaller scale. |
| Task 2. Independent extension | Pages 1–2 and 5. Fixed mirrored allocations, matched DoRA counts and a paired analysis of corrections and regressions. |
| Task 3. Controlled studies, repeated trials, plots and failures | Pages 2–7. Nine low-budget LoRA runs are reused within the 24-run grid. Matched steps, data, classifier, seeds and tensor counts control the quality comparison. Measured time varies. |
| Task 4. Interpretation and negative results | Pages 5–8. Paired outcomes, linguistic errors, partial support for the hypothesis, resource costs and threats to interpretation. |
| Length and sourcing | Eight pages including all main tables, figures and citations. No appendix is needed to interpret the findings. The full set of ten visualizations is available in results/full. |

## Assessment evidence

The weights below are the supplied rubric. They indicate the available points, without assigning a grade.

| Criterion | Points | Evidence |
|---|---:|---|
| Clarity and motivation | 2 | Report sections 1–2 define the directional question, motivation, prior evidence and scope of the replication. |
| Technical methodology and independent investigation | 3 | Section 3 and RESEARCH.md document the count derivation, fixed schedules, duplicate repair, pilot and controlled design. |
| Quality and completeness of experiments | 4 | Section 4, locked.json and the 24 histories cover all 72 epoch evaluations, both studies and complete seed pairing. |
| Analysis, interpretation and presentation | 3 | Sections 4–5 give quantitative and qualitative results, seven figures in the report plus supplementary tuning-loss, F1 and paired scatter plots, paired decision counts, failures, cost, limitations and lessons. |
| Correctness and completeness of implementation | 4 | Tensor checks, gradient logs, recovery tests, four actual resumptions, check_results.py and verify.py provide separate checks at training and analysis time. |
| Code quality, documentation and reproducibility | 4 | README.md, RESEARCH.md, the dependency lock, pinned inputs, isolated replication runner and executed notebook provide three paths for reviewing, recalculating and retraining. |
| Total available | 20 | References and source revisions are in section 6. |

The public repository omits downloaded assets, private monitoring records and checkpoints. Its CSV review path checks the published scores without loading local weights. Full asset checks use the original submission or a fresh training run.
