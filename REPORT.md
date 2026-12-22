# Does LoRA need the same rank in every layer?

**A budget-matched study of RoBERTa-base on SST-2**

## 1. Introduction

A small adapter budget leaves a practical choice. A model designer can distribute capacity evenly, concentrate it near the input or output, or spend some of it on learning weight magnitudes. Increasing rank everywhere also increases storage and optimizer state for each downstream task. On a single laptop GPU, a useful gain should justify the extra training cost.

**Research question.** At a fixed measured parameter count, does assigning more LoRA rank to early or late encoder layers improve SST-2 accuracy, and does either schedule reduce the gap to DoRA? We expected that depth could matter but left the direction open. Early layers might benefit from capacity for local cues, whereas later layers are closer to the decision head. We test the predictions of this hypothesis without claiming to identify a mechanism.

The mirrored schedules come from the project brief. We independently tested whether the assigned rank share predicts where the learned updates concentrate, and whether gains survive changes in the evaluated sentences or the seed set.

### Main findings

Uniform rank 8 achieved 93.39% accuracy. Both schedules gained one correct prediction per seed on average at low budget. Yet the first six layers accounted for 59.0% of squared update size under early-heavy allocation and only 13.2% under late-heavy allocation. The large shift in learned weights yielded identical mean accuracy. DoRA led at both budgets (93.58% and 93.62%), but paired intervals included zero.

## 2. Related work

Hu et al. [1] freeze the original weights and learn a low-rank update. A uniform rank gives every square projection the same budget. AdaLoRA [2] adapts the allocation using importance estimates. Our fixed schedules test whether depth alone provides a useful allocation rule without learning importance scores or tuning a pruning schedule.

DoRA [3] learns magnitude separately from direction. In [Table 15](https://arxiv.org/pdf/2402.09353#page=22), Liu et al. report 83.4% for DoRA and 80.7% for LoRA on PIQA with rank-32 LLaMA-7B. The BF16 weights alone require about 13 GiB, beyond our 8 GiB GPU. Our scaled replication tests the direction of that comparison on a different model and task.

RoBERTa [4] provides a 12-layer encoder with consistent projection dimensions. The Stanford Sentiment Treebank [5] contains compositional movie-review sentiment, including judgment reversals. Its binary GLUE task [6] lets us compare the same decisions across methods. We use the labeled development set as a final holdout because the official test labels are unavailable to this study.

<!-- page -->

## 3. Methodology

### Baseline and proposed schedules

We initialized [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) from a pinned checkpoint. All original encoder weights stayed frozen. Uniform rank 8 on 24 query and value projections was the baseline. The trainable two-class head contained 592,130 parameters in every arm.

For each frozen 768 by 768 matrix W, LoRA [1] learns W + (alpha/r) BA. A has r rows and 768 columns, and B has 768 rows and r columns. The cost is 1,536r weights. Query and value share a rank within each layer. DoRA adds 768 output magnitudes per projection. Dropping one rank from twelve projections offsets all 18,432 magnitudes. This changes both rank and parameterization, so the comparison cannot identify an isolated magnitude effect.

| Method | Low budget | High budget |
|---|---|---|
| Uniform | 8 throughout | 16 throughout |
| Early-heavy | 12 then 4 | 24 then 8 |
| Late-heavy | 4 then 12 | 8 then 24 |
| DoRA | 7 and 8 alternating | 15 and 16 alternating |

The two halves contain six layers each. PEFT rank and alpha patterns maintain alpha/r = 2. Every arm uses adapter dropout 0.05 and the same initialization policy, including zero B. Actual adapter counts were 294,912 and 589,824. With the head, totals were 887,042 and 1,181,954. The 3:1 rank ratio puts 75% of the rank in one half. Reversing it preserves the rank multiset. Numbering layers from 1, DoRA uses the lower rank in odd layers.

![Layer ranks](results/full/ranks.png)

### Two controlled investigations

**Study 1. Depth allocation.** At 294,912 adapter weights, compare uniform rank 8 against early-heavy and late-heavy LoRA. The comparison holds data, training steps and adapter count fixed. Three paired seeds give nine fits.

**Study 2. Budget and adapter method.** Cross all four methods with both budgets. Reuse Study 1, add three low-budget DoRA fits and twelve higher-budget fits. Compare methods within budgets and compare each method with itself after doubling its adapter count.

<!-- page -->

### Experimental setup and model selection

We stratified the [SST-2 training partition](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) with seed 42. To prevent identical texts crossing the boundary we exchanged 71 tuning rows with same-class singleton training rows. The final split contained 60,614 training rows and 6,735 tuning rows, with no shared lowercased, whitespace-normalized strings. Related phrases from the same review could still occur. The labeled development set remained reserved until every model had been selected. It contained 872 rows and shared no exact sentence with the official training set.

We paired classifier initialization and minibatch order by seed (42, 123, 2026) and verified both by hash. After the initially zero B factors updated, every intended trainable tensor received a finite nonzero gradient. Frozen weights received none.

We minimized binary-class cross-entropy with one fixed recipe. We used dynamic padding to a maximum of 128 tokens, BF16 autocast, FP32 weights, batch 32, matrix weight decay 0.01, fused AdamW, gradient clipping at 1 and a peak learning rate of 0.0002. A 342-update warmup preceded linear decay. Each epoch had 1,894 full batches plus six final examples, for 5,685 updates in total. We selected the earliest epoch maximizing tuning accuracy. Every run selected epoch three. The primary outcome was development accuracy. Secondary F1 treats positive sentiment as the positive class.

Four 63-step pilots used 2,000 training and 500 tuning examples per arm and were excluded from scoring. We trained on one RTX 3070 Laptop GPU (8 GiB) with PyTorch 2.7.1, CUDA 12.6 and PEFT 0.17.1.

## 4. Results

![Training loss](results/full/loss.png)

![Tuning accuracy](results/full/eval_accuracy.png)

Curves show three-seed means with one sample SD. Loss is averaged in groups of up to 50 updates. Early-heavy LoRA led on tuning accuracy at both budgets (93.19% and 93.49%), but its tuning advantage did not transfer to the reserved sentences.

<!-- page -->

### Locked development outcomes

Accuracy and positive F1 are percentages (mean ± sample SD, three seeds). Time and peak PyTorch allocations are means. Seed markers are offset for visibility.

| Adapter weights | Method | Accuracy | F1 | Seconds | GiB |
|---:|---|---:|---:|---:|---:|
| 294,912 | Uniform | 93.387 ± 0.239 | 93.523 ± 0.219 | 517.1 | 1.298 |
| 294,912 | Early-heavy | 93.502 ± 0.175 | 93.628 ± 0.166 | 527.5 | 1.298 |
| 294,912 | Late-heavy | 93.502 ± 0.132 | 93.643 ± 0.113 | 486.0 | 1.298 |
| 294,912 | DoRA | 93.578 ± 0.229 | 93.704 ± 0.204 | 671.9 | 1.474 |
| 589,824 | Uniform | 93.387 ± 0.403 | 93.533 ± 0.377 | 353.2 | 1.302 |
| 589,824 | Early-heavy | 93.349 ± 0.397 | 93.503 ± 0.367 | 357.6 | 1.302 |
| 589,824 | Late-heavy | 93.502 ± 0.175 | 93.642 ± 0.180 | 357.5 | 1.301 |
| 589,824 | DoRA | 93.616 ± 0.175 | 93.757 ± 0.161 | 561.8 | 1.479 |

![Accuracy and measured trainable parameters](results/full/accuracy.png)

### Where did weights change?

![Learned updates by depth](results/full/depth.png)

For each LoRA fit we summed squared Frobenius norms of 2BA in layers 1–6 and divided by the sum over all 24 projections. This measures weight change. DoRA's additional rescaling precludes that interpretation.

<!-- page -->

### Paired accuracy differences

Accuracy differences are first minus second in percentage points (pp). One decision is 0.115 pp per seed. The last column gives exploratory 95% paired bootstrap intervals.

| Budget | Contrast | 42 | 123 | 2026 | Mean | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Low | Early − uniform | +0.229 | −0.229 | +0.344 | +0.115 | [-0.268, 0.497] |
| Low | Late − uniform | +0.115 | −0.229 | +0.459 | +0.115 | [-0.229, 0.497] |
| Low | DoRA − uniform | +0.115 | +0.229 | +0.229 | +0.191 | [-0.153, 0.535] |
| Low | Early − DoRA | +0.115 | −0.459 | +0.115 | −0.076 | [-0.420, 0.268] |
| Low | Late − DoRA | 0 | −0.459 | +0.229 | −0.076 | [-0.344, 0.191] |
| Low | Late − early | −0.115 | 0 | +0.115 | 0 | [-0.382, 0.382] |
| High | Early − uniform | −0.229 | −0.115 | +0.229 | −0.038 | [-0.420, 0.344] |
| High | Late − uniform | −0.459 | +0.459 | +0.344 | +0.115 | [-0.306, 0.535] |
| High | DoRA − uniform | 0 | +0.459 | +0.229 | +0.229 | [-0.115, 0.612] |
| High | Early − DoRA | −0.229 | −0.573 | 0 | −0.268 | [-0.726, 0.191] |
| High | Late − DoRA | −0.459 | 0 | +0.115 | −0.115 | [-0.535, 0.306] |
| High | Late − early | −0.229 | +0.573 | +0.115 | +0.153 | [-0.344, 0.688] |

We resampled 872 sentence IDs with replacement 10,000 times (seed 6953), retaining every fit for each sampled ID. The 2.5th and 97.5th percentiles describe sentence sampling for these fixed models. They assume independent sentences and do not cover new training seeds or adjust for multiple contrasts.

Every interval spans zero. This leaves small gains and losses plausible. With seed 2026 omitted, the low-budget late-heavy advantage becomes −0.057 pp. Omitting seed 123 produces the same reversal at high budget. DoRA stays ahead of uniform on average under every one-seed omission.

### Changes relative to uniform LoRA

Each row counts errors fixed and introduced relative to uniform LoRA across 872 sentences and three seeds.

| Budget | Method | Corrections | Regressions | Net correct |
|---|---|---:|---:|---:|
| Low | Early-heavy | 13 | 10 | +3 |
| Low | Late-heavy | 13 | 10 | +3 |
| Low | DoRA | 11 | 6 | +5 |
| High | Early-heavy | 16 | 17 | -1 |
| High | Late-heavy | 16 | 13 | +3 |
| High | DoRA | 13 | 7 | +6 |

At high budget, early-heavy corrected 16 errors but introduced 17. DoRA preserved more correct decisions.

<!-- page -->

### Which sentences changed?

The four methods disagreed on 43 low-budget and 56 high-budget sentence–seed combinations, covering 45 distinct sentences altogether. All 24 models missed the same 39 sentences. These shared failures explain much of the remaining error. Case-insensitive cue lists flagged 196 sentences for negation (e.g., not, never, n't, without) and 161 for contrast (e.g., but, yet, although). Slices overlap, and contrast words alone do not establish mixed sentiment.

| Mean errors per seed | Uniform | Early | Late | DoRA |
|---|---:|---:|---:|---:|
| Negation, low | 16.33 | 15.00 | 15.00 | 14.67 |
| Negation, high | 16.33 | 16.67 | 15.33 | 15.67 |
| Contrast, low | 10.67 | 10.67 | 10.67 | 10.67 |
| Contrast, high | 10.33 | 9.67 | 9.67 | 10.67 |

Screens overlap and mark surface cues. Low-budget DoRA made five fewer negation-screen errors than uniform across three seeds and tied outside that screen. This post hoc pattern does not establish better negation reasoning.

### Negation and mixed sentiment

We chose these illustrative cases after scoring. Each cell shows low / high predictions in seed order 42, 123, 2026. A 1 means positive.

| SST-2 ID | Gold | Uniform | Early | Late | DoRA |
|---|---:|---|---|---|---|
| 139 | 0 | 111 / 101 | 001 / 101 | 010 / 100 | 001 / 101 |
| 685 | 1 | 000 / 100 | 000 / 000 | 110 / 001 | 001 / 100 |
| 481 | 1 | 110 / 100 | 100 / 110 | 100 / 110 | 100 / 000 |
| 546 | 1 | 000 / 000 | 000 / 000 | 000 / 010 | 100 / 000 |
| 724 | 0 | 111 / 110 | 111 / 111 | 111 / 111 | 111 / 111 |

- **139.** “it's not the ultimate depression-era gangster movie.” Negation weakens a superlative. Uniform low-budget LoRA predicted positive every time. Each alternative corrected two seeds, but the identity of the missed seed varied.
- **685.** “no screen fantasy-adventure in recent memory has the showmanship of clones' last 45 minutes.” The negative quantifier praises the film by excluding rivals. Low-budget late-heavy got two seeds right. Early-heavy missed all six runs. This reverses the simple association of “no” with criticism.
- **481.** “funny but perilously slight.” The gold label favors the praise despite a strong reservation. High-budget DoRA predicted negative on every seed. Both depth schedules recovered the positive label on two seeds. The annotation forces one judgment on genuinely mixed language.
- **546.** The reviewer calls a horror movie morose, humorless and flawed but commends its direct approach to creepiness. Only low-budget DoRA at seed 42 and high-budget late-heavy at seed 123 recovered the positive judgment. A favorable main clause competes with several negative descriptions.
- **724.** “it's everything you don't go to the movies for.” Only high-budget uniform at seed 2026 predicted the negative label. The scope of the contracted negation changes an otherwise enthusiastic construction. This example resists a simple ranking of methods.

<!-- page -->

## 5. Discussion

**Depth.** The two schedules moved weight changes in opposite directions. Early-layer shares under early, uniform and late allocation averaged 59.0%, 32.4% and 13.2% at low budget and 60.2%, 31.8% and 13.9% at high budget. Even uniform rank concentrated weight movement in later layers. Strong redistribution with weak changes in accuracy argues against a simple link between update size and usefulness.

**Budget.** Low-budget schedules narrowed the observed DoRA gap from 0.191 to 0.076 pp. At high budget, late-heavy narrowed it from 0.229 to 0.115 pp while early-heavy widened it to 0.268 pp. Doubling the budget changed the late-minus-uniform advantage by 0.000 pp (paired interval −0.535 to +0.535) and the early-minus-uniform advantage by −0.153 pp (−0.688 to +0.344). Neither interaction is well resolved.

**Resource cost.** Across 3.194 measured hours, DoRA used about 0.177 GiB more peak allocated memory than uniform and averaged 155 and 209 extra seconds at low and high budget. Restricting the comparison to pairs without resumptions left two pairs per budget. DoRA took 213–263 additional seconds at low budget and 121–154 at high budget. This direction persisted even after excluding interrupted pairs.

![Training time](results/full/seconds.png)

![Memory allocation](results/full/peak_GiB.png)

Times include training, validation, logging and checkpoint writes. Cooling pauses affected earlier runs and ended during the last low-budget DoRA fit. A power transition, the monitor change and two RAM pauses led to four resumptions. Times exclude downtime and lost work. Fixed run order and changing conditions prevent attributing faster high-budget runs to the larger budget.

<!-- page -->

### Limitations and lessons learned

Our hypothesis received limited descriptive support. The small mean improvements changed sign across seeds. At high budget, early-heavy fixed 16 errors but introduced 17. Extra capacity may shift borderline decisions in both directions, leaving accuracy almost unchanged. The examples illustrate this trade-off without identifying an internal linguistic mechanism.

One possible explanation for the tuning reversal is that training-set phrases differ from the complete review sentences in the reserved split. Related fragments may remain after exact duplicate removal. Three seeds on one task cannot distinguish this explanation from ordinary variation. Pairing by seed and reviewing individual regressions made those uncertainties visible.

Matching the DoRA count changes parameterization and rank together. Future work should include equal-rank DoRA as a diagnostic, additional seeds and randomized execution order.

### Conclusion

DoRA matched or beat uniform LoRA in all six seed-budget pairs, agreeing with the direction reported in Table 15 [3]. The original PIQA gap was 2.7 pp. Our SST-2 gaps were roughly 0.2 pp under different tasks, architectures and rank controls. This is a directional replication only. If GPU memory matters, uniform rank 8 remains a defensible default. High-budget DoRA had the highest observed accuracy and F1, with just one more correct decision across three seeds than low-budget DoRA.

## 6. References

[1] Hu, E. J., et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR.

[2] Zhang, Q., et al. (2023). [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512). ICLR.

[3] Liu, S.-Y., et al. (2024). [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353). ICML. Appendix A.8, Table 15.

[4] Liu, Y., et al. (2019). [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692). arXiv:1907.11692.

[5] Socher, R., et al. (2013). [Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank](https://aclanthology.org/D13-1170/). EMNLP, pp. 1631–1642.

[6] Wang, A., et al. (2019). [GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding](https://arxiv.org/abs/1804.07461). ICLR.

The [public repository](https://github.com/3087577508/roberta-lora-dora-sst2) includes pinned input revisions, scripts, the executed notebook, seed-level results, full curves and prediction IDs.

### Reproducibility resources

[FacebookAI RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) revision e2da8e2f811d1448a5b465c236feacd80ffbac7b.

[NYU MLL GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c.

[Hugging Face PEFT](https://github.com/huggingface/peft/tree/v0.17.1) version 0.17.1 implements both adapters.
