# Research log and implementation guide

This retrospective links decisions to the retained evidence. Git history begins with packaging the completed study. The experiment records establish the order of model selection and evaluation.

## 1. Define the comparison

The published PIQA comparison used rank-32 LLaMA-7B. An ordinary BF16 copy of the base weights alone exceeds the local GPU capacity. We adopted the scaled alternative described in the project brief. The testable question became whether a depth schedule improves accuracy under the same measured trainable count.

A 768-wide query or value projection adds 1,536 weights per rank unit. At rank 8 there are 24 × 8 × 1,536 = 294,912 weights. Moving four units from each late projection to its early counterpart leaves the count unchanged. DoRA uses 24 × 768 magnitude parameters. Removing one rank from 12 projections exactly compensates for that cost. Inspect [the rank figure](results/full/ranks.png) and [a DoRA tensor audit](results/full/dora-8-42/gradients.csv).

## 2. Audit before comparing

The inherited implementation checked trainability flags but did not verify actual gradients. B starts at zero, which can make A gradients zero on the first backward pass. The revised code checks nonzero finite norms after updates and requires all frozen tensors to have no gradient. The eight [smoke tests](results/smoke/training.csv) also clear trainable tensors, recreate the optimizer, restore a checkpoint and complete the next update.

A first stratified split had disjoint indices yet 71 identical sentences in both partitions. We stopped the initial comparison, swapped the affected tuning rows with training singletons of the same class and restarted. The final split preserves the class counts. No text normalized for whitespace and case crosses this boundary. This check does not detect related fragments.

## 3. Pilot and freeze the recipe

The [four pilots](results/pilot/training.csv) all achieved 58.4% tuning accuracy after 63 steps. This was a throughput check. It did not rank methods. Peak allocated GPU memory was under 1.33 GiB in these pilots, allowing a single batch of 32 in place of four groups of eight. A sustained-load trial exposed a difference between short pilots and long training. It was archived separately and excluded.

[Configuration](results/full/config.json) records the grid, versions, primary metric, selection rule and file hashes. [Split indices](results/full/split.npz) refer to row positions in the pinned train parquet. For each seed, the initial head and each epoch's data order were paired. One recipe and three validation trials per arm avoid a hyperparameter search advantage.

## 4. Execute, recover and lock

All four lower-budget methods ran at seeds 42, 123 and 2026 before the higher budget. The following runs resumed from real checkpoints.

| Run | Last saved update | Reason |
|---|---:|---|
| late-8-2026 | 3,250 | External power transition |
| dora-8-2026 | 5,500 | Temperature monitoring and cooling ended |
| dora-16-123 | 1,900 | Low available host memory |
| early-16-2026 | 2,000 | Low available host memory |

The monitoring change updated only the guard digest in the manifest. The training protocol and data were unchanged. [Training CSV](results/full/training.csv) records resume counts. History files retain all 5,685 updates per run. The [locked selections](results/full/locked.json) contain the selected checkpoint hashes. The official development parquet was requested only after the 24 selections were locked.

## 5. Interpret with paired observations

The low-budget schedules both gained three net correct decisions across three seeds. High-budget early-heavy corrected 16 uniform errors but introduced 17. High-budget DoRA corrected 13 and introduced seven. This explains why more corrections need not improve final accuracy. The [paired table](results/full/paired_pp.csv) shows that method rankings can change with the seed. On IDs 139 and 685 the surface negation cue has different implications. The [report](REPORT.md) includes a close reading and examples of mixed sentiment.

## 6. Post hoc diagnostics

The original study and its selection lock are unchanged. The two fixed schedules were specified in the brief. Our additional question is whether allocating rank to one half actually moves the learned updates there. For each selected LoRA projection, we computed the squared Frobenius norm of the scaled product 2BA in double precision. The dense calculation and 4 times the trace of (AA-transpose)(B-transpose B) agreed within a relative tolerance of 1e-10. We normalized within each fit before averaging percentages. All three early-heavy shares exceeded the uniform shares, which exceeded the late-heavy shares at both budgets. These are parameter movements. They cannot identify which layer caused an individual prediction.

The sentence bootstrap treats each 872-row development set as a common sample. Average the signed correctness difference across the three fixed seeds within each ID, then resample 872 IDs with replacement, using the same draws for all contrasts. We used 10,000 draws from NumPy default_rng(6953) and percentile endpoints. The interactions compare those differences at high and low budget. No multiple-testing correction was applied. The intervals omit between-training uncertainty and assume independent sentence IDs. Leave-one-seed-out results illustrate sensitivity without estimating a new-seed distribution.

For elapsed time, we additionally kept only seed-matched pairs in which neither run resumed. The remaining DoRA differences were positive in all four pairs. Fixed method order and within-run cooling remain uncontrolled. No new tuning or data selection used these analyses.

## Where to inspect the code

| File | Entry points and invariants |
|---|---|
| [prepare.py](prepare.py) | Fetch pinned model and training resources. The optional archive path validates the entire lock before restoring development data. |
| [replicate.py](replicate.py) | Create a separate workspace and run smoke, pilot and full stages in order. |
| [run.py](run.py) | ranks and build define schedules and inspect PEFT modules. data checks the split. train restores state, clips gradients, selects epochs and logs actual counts. main checks paired hashes and writes the lock. |
| [guard.py](guard.py) and [resume.py](resume.py) | Enforce AC and available-memory checks. Only transient RAM stops are eligible for bounded automatic retries. |
| [evaluate.py](evaluate.py) | Check grid completeness, load selected trainable tensors and write row-level probabilities. |
| [analyze.py](analyze.py) | Recalculate metrics, align examples, generate paired comparisons, aggregate error screens and render figures. |
| [check_results.py](check_results.py) | Independent standard-library recomputation of the published accuracy, F1, dispersion, tuning decisions and paired differences. |
| [verify.py](verify.py) | Check original assets and model files after full training, including tensor sizes and observed gradient evidence. |
| [depth.py](depth.py) | Extract and plot per-fit weight changes across layers. |
| [sensitivity.py](sensitivity.py) | Resample aligned decisions and check sensitivity to seeds and interrupted runs. |
| [test_study.py](test_study.py) | Nine regression tests, including deliberate failures on in-memory copies. |
| [publish.py](publish.py) | Render the fixed report layout from Markdown and vector figures. |

For a future experiment, randomize execution order, add seeds and include a separate equal-rank DoRA arm. That arm would isolate a different question because its parameter count would be larger.
