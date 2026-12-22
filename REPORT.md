# Does LoRA need the same rank in every layer?

**A budget-matched study of RoBERTa-base on SST-2**

## 1. Introduction

A small adapter budget leaves a practical choice. A model designer can distribute capacity evenly, concentrate it near the input or output, or spend some of it on learning weight magnitudes. Increasing rank everywhere also increases storage and optimizer state for each downstream task. On a single laptop GPU, a useful gain should justify the extra training cost.

**Research question.** At a fixed measured parameter count, does assigning more LoRA rank to early or late encoder layers improve SST-2 accuracy, and does either schedule reduce the gap to DoRA? We expected that depth could matter but left the direction open. Early layers might benefit from capacity for local cues, whereas later layers are closer to the decision head. We test the predictions of this hypothesis without claiming to identify a mechanism.

We tested fixed, mirrored schedules on RoBERTa-base. To separate parameter count from where the weights are used, we also compensated for DoRA's learned magnitudes. Our independent analysis counts both errors corrected and new errors introduced on the same sentences.

### Main findings

Moving rank toward either end of the encoder improved low-budget mean accuracy by one correct prediction per seed on 872 sentences. At the higher budget only the late-heavy schedule retained this mean advantage. Neither schedule consistently beat uniform LoRA. DoRA delivered the highest mean accuracy at both budgets, 93.58% and 93.62%, while consuming about 0.177 GiB more peak allocated memory than uniform LoRA. Its best mean exceeded low-budget late-heavy LoRA by just 0.115 percentage points. These results favor low-budget LoRA when cost matters. They provide little evidence for one universally preferable depth schedule.

## 2. Related work

Hu et al. [1] freeze the original weights and learn a low-rank update. A uniform rank gives every square projection the same budget. AdaLoRA [2] adapts the allocation using importance estimates. Our fixed schedules test whether depth alone provides a useful allocation rule without learning importance scores or tuning a pruning schedule.

DoRA [3] learns magnitude separately from direction. In [Table 15](https://arxiv.org/pdf/2402.09353#page=22), Liu et al. report 83.4% for DoRA and 80.7% for LoRA on PIQA with rank-32 LLaMA-7B. The BF16 weights alone require about 13 GiB, beyond our 8 GiB GPU. Our scaled replication tests the direction of that comparison on a different model and task.

RoBERTa [4] provides a 12-layer encoder with consistent projection dimensions. The Stanford Sentiment Treebank [5] contains compositional movie-review sentiment, including judgment reversals. Its binary GLUE task [6] lets us compare the same decisions across methods. We use the labeled development set as a final holdout because the official test labels are unavailable to this study.

<!-- page -->

## 3. Methodology

### Baseline and proposed schedules

We initialized [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) from a pinned checkpoint. All original encoder weights stayed frozen. Uniform rank 8 on 24 query and value projections was the baseline. The trainable two-class head contained 592,130 parameters in every arm.

For a 768 by 768 projection, [LoRA](https://arxiv.org/abs/2106.09685) trains two factors with 1,536r weights. We set the same rank for query and value in each layer. DoRA learns 768 additional output magnitudes per projection. Reducing twelve projection ranks by one offsets all 18,432 magnitudes. This changes both rank and parameterization, so the comparison cannot identify an isolated magnitude effect.

| Method | Low budget | High budget |
|---|---|---|
| Uniform | 8 throughout | 16 throughout |
| Early-heavy | 12 then 4 | 24 then 8 |
| Late-heavy | 4 then 12 | 8 then 24 |
| DoRA | 7 and 8 alternating | 15 and 16 alternating |

The two halves contain six layers each. PEFT rank and alpha patterns maintain alpha/r = 2. Every arm uses adapter dropout 0.05 and the same initialization policy, including zero B. Actual adapter counts were 294,912 and 589,824. With the head, totals were 887,042 and 1,181,954. The optional uniform same-rank DoRA diagnostic would exceed these counts and was excluded from the fixed 24-run study.

![Layer ranks](results/full/ranks.png)

### Two controlled investigations

**Study 1. Depth allocation.** At 294,912 adapter weights, compare uniform rank 8 against early-heavy and late-heavy LoRA. Only the allocation changes. Three paired seeds give nine fits.

**Study 2. Budget and adapter method.** Cross all four methods with both budgets. Reuse Study 1, add three low-budget DoRA fits and twelve higher-budget fits. Compare methods within budgets and compare each method with itself after doubling its adapter count.

<!-- page -->

### Experimental setup and model selection

We stratified the [SST-2 training partition](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) with seed 42. To prevent identical texts crossing the boundary we exchanged 71 tuning rows with same-class singleton training rows. The final split contained 60,614 training rows and 6,735 tuning rows, with no shared lowercased, whitespace-normalized strings. Related phrases from the same review could still occur. The labeled development set remained reserved until every model had been selected. It contained 872 rows and shared no exact sentence with the official training set.

We paired classifier initialization and minibatch order by seed (42, 123, 2026) and verified both by hash. After the initially zero B factors updated, every intended trainable tensor received a finite nonzero gradient. Frozen weights received none.

One fixed training recipe gave each arm three opportunities for selection. We used dynamic padding to a maximum of 128 tokens, BF16 autocast, FP32 weights, batch 32, matrix weight decay 0.01, fused AdamW, gradient clipping at 1 and a peak learning rate of 0.0002. A 342-update warmup preceded linear decay. Each epoch included 1,894 full batches and six final examples. We selected the earliest epoch maximizing tuning accuracy. Every run selected epoch three. The primary outcome was development accuracy. Secondary F1 treats positive sentiment as the positive class.

Four 63-step pilots used 2,000 training and 500 tuning examples per arm and were excluded from scoring. We trained on one RTX 3070 Laptop GPU (8 GiB) with PyTorch 2.7.1, CUDA 12.6 and PEFT 0.17.1.

## 4. Results

![Training loss](results/full/loss.png)

![Tuning accuracy](results/full/eval_accuracy.png)

Curves show three-seed means with one sample SD. Loss is averaged in groups of up to 50 updates. Early-heavy LoRA led on tuning accuracy at both budgets (93.19% and 93.49%), but its tuning advantage did not transfer to the reserved sentences.

<!-- page -->

### Locked development outcomes

Accuracy and positive F1 are percentages, shown as mean ± sample SD across three paired seeds. Times and peak PyTorch allocations are means. Seed markers are offset horizontally within each measured count for readability.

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

![Positive-class F1](results/full/f1.png)

<!-- page -->

### Paired accuracy differences

Each entry is the first method minus the second in percentage points. A single changed decision corresponds to 0.115 points in one seed.

| Budget | Contrast | 42 | 123 | 2026 | Mean |
|---|---|---:|---:|---:|---:|
| Low | Early − uniform | +0.229 | −0.229 | +0.344 | +0.115 |
| Low | Late − uniform | +0.115 | −0.229 | +0.459 | +0.115 |
| Low | DoRA − uniform | +0.115 | +0.229 | +0.229 | +0.191 |
| Low | Early − DoRA | +0.115 | −0.459 | +0.115 | −0.076 |
| Low | Late − DoRA | 0 | −0.459 | +0.229 | −0.076 |
| High | Early − uniform | −0.229 | −0.115 | +0.229 | −0.038 |
| High | Late − uniform | −0.459 | +0.459 | +0.344 | +0.115 |
| High | DoRA − uniform | 0 | +0.459 | +0.229 | +0.229 |
| High | Early − DoRA | −0.229 | −0.573 | 0 | −0.268 |
| High | Late − DoRA | −0.459 | 0 | +0.115 | −0.115 |

![Paired contrasts](results/full/paired.png)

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

The four methods disagreed on 43 low-budget and 56 high-budget sentence–seed combinations, covering 45 distinct sentences altogether. All 24 models missed the same 39 sentences. These shared failures explain much of the remaining error. A cue screen found 196 examples containing negation-related terms and 161 containing contrast markers. Slices overlap, and contrast words alone do not establish mixed sentiment.

| Mean errors per seed | Uniform | Early | Late | DoRA |
|---|---:|---:|---:|---:|
| Negation, low | 16.33 | 15.00 | 15.00 | 14.67 |
| Negation, high | 16.33 | 16.67 | 15.33 | 15.67 |
| Contrast, low | 10.67 | 10.67 | 10.67 | 10.67 |
| Contrast, high | 10.33 | 9.67 | 9.67 | 10.67 |

Cue groups overlap. A contrast word does not guarantee mixed sentiment. The low-budget DoRA gain over uniform on negation cues accounts for the full net improvement, while the contrast subset shows a tie.

### Negation and mixed sentiment

The following cases were selected after scoring to illustrate contrasting behaviors. Triplets give predictions for seeds 42, 123 and 2026 in that order. Each cell lists low then high budget. A 1 means positive.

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

**Depth.** At low budget both schedules won on two seeds and lost on seed 123. Early-heavy beat DoRA twice yet lost by four examples on the remaining seed, enough to reverse its mean. Both schedules closed 60% of the small mean DoRA–uniform gap. Late-heavy closed half the gap at high budget, while early-heavy fell below uniform. The late-heavy advantage over uniform ranged from four fewer to four more correct predictions at high budget. There is no seed-stable depth winner.

**Budget.** Doubling the adapter count changed mean accuracy by 0.000 points for uniform and late-heavy, −0.153 for early-heavy and +0.038 for DoRA. Higher capacity raised tuning accuracy but did little for held-out accuracy. DoRA matched or exceeded uniform in all six comparisons. Its mean leads correspond to five and six net additional correct decisions across three seeds. This agrees directionally with Table 15. Three seeds on one shared evaluation set do not establish a population effect or explain why the gap differs from PIQA.

**Resource cost.** The accumulated measured training time was 3.194 hours on one RTX 3070 Laptop GPU, including within-run validation, logging and checkpoint writes. DoRA averaged 155 seconds longer than uniform at low budget and 209 seconds longer at high budget. Its additional magnitude and normalization work is consistent with the observed overhead. Peak allocation increased about 0.177 GiB at both budgets. The LoRA schedules had nearly identical peaks. Low-budget late-heavy was faster on average, but its resumed run had a shorter measured time and the first two seeds were slower or nearly tied relative to uniform.

![Training time](results/full/seconds.png)

![Memory allocation](results/full/peak_GiB.png)

Cooling pauses affected earlier runs and ended during the last low-budget DoRA fit. A power transition, the monitor change and two RAM pauses led to four resumptions. Times exclude downtime and lost work. Fixed run order and changing conditions prevent attributing faster high-budget runs to the larger budget.

<!-- page -->

### Limitations and lessons learned

Our hypothesis received partial support. Both depth schedules narrowed the mean gap to DoRA at low budget. Seed-dependent reversals and the tiny changes after doubling rank suggest that a fixed preference for one half of the encoder is too coarse to reliably help here. A single changed prediction moves accuracy by 0.115 percentage points.

One possible explanation for the tuning reversal is that training-set phrases differ from the complete review sentences in the reserved split. Related fragments may remain after exact duplicate removal. Three seeds on one task cannot distinguish this explanation from ordinary variation. Pairing by seed and reviewing individual regressions made those uncertainties visible.

Matching the DoRA count changes parameterization and rank together. Future work should include equal-rank DoRA as a diagnostic, additional seeds and randomized execution order.

### Conclusion

The low-budget depth schedules each gained one correct decision per seed on average, but individual seed effects changed sign. Low-budget late-heavy LoRA is a reasonable cost-conscious choice on this task. High-budget DoRA achieved the largest observed accuracy and F1 if those outcomes take priority. Its mean accuracy improvement over low-budget DoRA was only one net additional correct decision across three seeds. Replication with more seeds, randomized run order, another task and a same-rank DoRA diagnostic would help distinguish stable allocation effects from ordinary variation.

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
