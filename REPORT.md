# Does LoRA need the same rank in every layer?

**A budget-matched study of RoBERTa-base on SST-2**

## 1. Introduction

A small adapter budget leaves a practical choice. A model designer can distribute capacity evenly, concentrate it near the input or output, or spend some of it on learning weight magnitudes. Increasing rank everywhere also increases storage and optimizer state for each downstream task. On a single laptop GPU, a useful gain should justify the extra training cost.

**Research question.** At a fixed measured parameter count, does assigning more LoRA rank to early or late encoder layers improve SST-2 accuracy, and does either schedule reduce the gap to DoRA? We expected that depth could matter but left the direction open. Early layers might benefit from capacity for local cues, whereas later layers are closer to the decision head. We test the predictions of this hypothesis without claiming to identify a mechanism.

**Study design.** We compared four methods at two budgets across three paired seeds. Our contribution is a controlled comparison of two fixed, mirrored schedules, with an exact count adjustment for DoRA and an audit of which sentences change classification.

### Main findings

Moving rank toward either end of the encoder improved low-budget mean accuracy by one correct prediction per seed on 872 sentences. At the higher budget only the late-heavy schedule retained this mean advantage. Neither schedule consistently beat uniform LoRA. DoRA delivered the highest mean accuracy at both budgets, 93.58% and 93.62%, while consuming about 0.177 GiB more peak allocated memory than uniform LoRA. Its best mean exceeded low-budget late-heavy LoRA by just 0.115 percentage points. These results favor low-budget LoRA when cost matters. They provide little evidence for one universally preferable depth schedule.

The comparisons are descriptive. Three seeds share the same 872 sentences, and one corrected decision changes a seed's accuracy by about 0.115 percentage points. We therefore report paired differences and examples alongside means.

<!-- page -->

## 2. Related work

### Low-rank updates and allocation

Hu et al. [1] freeze the pretrained weights and learn a product of two smaller matrices. In a square projection of width d, an update of rank r costs 2dr trainable weights. This gives us a way to move capacity across layers while holding the total fixed. A uniform rank is a natural baseline because each target here has the same shape.

Zhang et al. [2] introduced AdaLoRA, which uses importance estimates to allocate a training budget dynamically through a singular-value parameterization. Our schedules are fixed before training. They isolate a narrower question about encoder depth and avoid adding a scoring rule, pruning schedule or extra hyperparameter trials. A weak result for a fixed schedule would leave adaptive allocation an open question.

### Magnitude and direction

Liu et al. [3] separate weight magnitude from direction and apply low-rank adaptation to direction. Their comparison motivates a second control. Equal rank gives DoRA more trainable weights because it also learns magnitudes. We reduce its rank at alternating layers to match counts. This also creates a rank-pattern difference that limits causal attribution.

[Liu et al., ICML 2024, Table 15](https://arxiv.org/pdf/2402.09353#page=22) report 80.7% for rank-32 LoRA and 83.4% for rank-32 DoRA on PIQA with LLaMA-7B. The seven-billion-parameter weights alone would require roughly 13 GiB in BF16, exceeding the 8 GiB GPU available here. We conducted the brief's **scaled replication** using an encoder, binary classification, learned head, lower ranks, query and value projections, and matched adapter counts. Only the direction of the DoRA comparison carries over. PIQA prompts, task scoring and absolute accuracy are outside this replication.

### Benchmark choice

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

<!-- page -->

### Experimental setup and model selection

We stratified the [SST-2 training partition](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) with seed 42. To prevent identical texts crossing the boundary we exchanged 71 tuning rows with same-class singleton training rows. The final split contained 60,614 training rows and 6,735 tuning rows, with no shared lowercased, whitespace-normalized strings. Related phrases from the same review could still occur. The labeled development set remained reserved until every model had been selected. It contained 872 rows and shared no exact sentence with the official training set.

Study 1 uses the nine lower-budget LoRA runs. Study 2 reuses those runs, adds three lower-budget DoRA runs and twelve higher-budget runs. Seeds 42, 123 and 2026 pair the initial classifier and minibatch permutations across all eight arms. Hashes verified both controls. A gradient audit checked every trainable tensor after the initially zero B matrices had updated. No frozen parameter received gradients.

One fixed training recipe gave each arm three opportunities for selection. We used dynamic padding to a maximum of 128 tokens, BF16 autocast, FP32 weights, batch 32, matrix weight decay 0.01, fused AdamW, gradient clipping at 1 and a peak learning rate of 0.0002. A 342-update warmup preceded linear decay. Each epoch included 1,894 full batches and six final examples. We selected the earliest epoch maximizing tuning accuracy. Every run selected epoch three. The primary outcome was development accuracy. Secondary F1 treats positive sentiment as the positive class.

Four engineering pilots used 2,000 training and 500 tuning examples each. They took 3.97–6.58 seconds and reached 58.4% tuning accuracy after 63 updates. The short pilot established feasibility only. Sustained-load cooling, validation size and host contention limit extrapolation from it.

The experiment ran on one NVIDIA GeForce RTX 3070 Laptop GPU with 8 GiB VRAM, a Ryzen 9 5900HS and 15.4 GiB visible system RAM. The software stack used Python 3.12.10, PyTorch 2.7.1 with CUDA 12.6, Transformers 4.55.4 and PEFT 0.17.1.

### Learning dynamics

![Training loss](results/full/loss.png)

The lines show means over three seeds with one sample SD. Each point averages up to 50 successive updates within a run. Training losses overlap closely, so the final comparison uses the locked development predictions.

<!-- page -->

## 4. Results

### Validation trajectories

![Tuning accuracy](results/full/eval_accuracy.png)

Loss fell rapidly in the first few hundred updates, followed by slower improvements. Early-heavy LoRA had the highest mean selected tuning accuracy at both budgets (93.19% and 93.49%). Its advantage failed to transfer to the final ranking. The tuning partition contains training-set phrases and the reserved evaluation uses complete review sentences. This distribution difference is a plausible contributor, alongside seed variation.

![Tuning loss](results/full/eval_loss.png)

The tuning accuracy curves rise through the last epoch. Tuning loss also reflects confidence on incorrect predictions, so its minimum may differ from the accuracy maximum. We applied the same preselected accuracy rule to every arm.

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

<!-- page -->

### Which decisions changed relative to uniform LoRA?

For each method we paired every prediction with uniform LoRA on the same sentence, seed and budget. A correction changes a wrong uniform decision to a correct one. A regression does the reverse. Each row covers 2,616 sentence-seed decisions from 872 sentences evaluated three times.

| Budget | Method | Corrections | Regressions | Net correct |
|---|---|---:|---:|---:|
| Low | Early-heavy | 13 | 10 | +3 |
| Low | Late-heavy | 13 | 10 | +3 |
| Low | DoRA | 11 | 6 | +5 |
| High | Early-heavy | 16 | 17 | -1 |
| High | Late-heavy | 16 | 13 | +3 |
| High | DoRA | 13 | 7 | +6 |

Both high-budget depth schedules corrected more baseline errors than DoRA. DoRA retained more of the baseline's correct decisions. The resulting six-decision advantage over uniform is small enough that a few ambiguous reviews can change the ranking. These counts describe the observed decisions and do not treat repeated sentences as independent evidence.

### Which sentences changed?

The four methods disagreed on 43 low-budget and 56 high-budget sentence–seed combinations, covering 45 distinct sentences altogether. All 24 models missed the same 39 sentences. These shared failures explain much of the remaining error. A cue screen found 196 examples containing negation-related terms and 161 containing contrast markers. Slices overlap, and contrast words alone do not establish mixed sentiment.

| Mean errors per seed | Uniform | Early | Late | DoRA |
|---|---:|---:|---:|---:|
| Negation, low | 16.33 | 15.00 | 15.00 | 14.67 |
| Negation, high | 16.33 | 16.67 | 15.33 | 15.67 |
| Contrast, low | 10.67 | 10.67 | 10.67 | 10.67 |
| Contrast, high | 10.33 | 9.67 | 9.67 | 10.67 |

DoRA's low-budget net advantage over uniform on the negation screen equals its overall net advantage. Outside the screen their total correct counts agree, although individual predictions can differ. At high budget late-heavy made fewer errors than DoRA on both screens despite trailing overall. This pattern cautions against interpreting the overall advantage as broad linguistic superiority.

<!-- page -->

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

These readings describe plausible ambiguities. Predictions alone cannot identify which tokens drove each decision. The example table links each prediction and probability to its SST-2 row ID.

<!-- page -->

## 5. Discussion

**Depth.** At low budget both schedules won on two seeds and lost on seed 123. Early-heavy beat DoRA twice yet lost by four examples on the remaining seed, enough to reverse its mean. Both schedules closed 60% of the small mean DoRA–uniform gap. Late-heavy closed half the gap at high budget, while early-heavy fell below uniform. The late-heavy advantage over uniform ranged from four fewer to four more correct predictions at high budget. There is no seed-stable depth winner.

**Budget.** Doubling the adapter count changed mean accuracy by 0.000 points for uniform and late-heavy, −0.153 for early-heavy and +0.038 for DoRA. Higher capacity raised tuning accuracy but did little for held-out accuracy. DoRA matched or exceeded uniform in all six comparisons. Its mean leads correspond to five and six net additional correct decisions across three seeds. This agrees directionally with Table 15. Three seeds on one shared evaluation set do not establish a population effect or explain why the gap differs from PIQA.

**Resource cost.** The accumulated measured training time was 3.194 hours on one RTX 3070 Laptop GPU, including within-run validation, logging and checkpoint writes. DoRA averaged 155 seconds longer than uniform at low budget and 209 seconds longer at high budget. Its additional magnitude and normalization work is consistent with the observed overhead. Peak allocation increased about 0.177 GiB at both budgets. The LoRA schedules had nearly identical peaks. Low-budget late-heavy was faster on average, but its resumed run had a shorter measured time and the first two seeds were slower or nearly tied relative to uniform.

![Training time](results/full/seconds.png)

![Memory allocation](results/full/peak_GiB.png)

<!-- page -->

### Limitations and lessons learned

Training order was fixed. During low-budget runs the laptop used periodic thermal checks and cooling pauses until step 5,500 of the last DoRA run. Temperature polling and cooling were then disabled. A power transition, the monitor change and two RAM pauses produced four resumptions. Recorded times exclude downtime, repeated work after the last saved step and final scoring. They include cooling inside timed segments. The higher-budget runs therefore cannot establish that more parameters accelerated training. Memory pressure also varied across arms. The timing comparison describes this laptop under these conditions.

**Data and inference.** The three runs per arm quantify sensitivity to initialization and minibatch order. They cannot establish performance on another task or quantify all uncertainty about new reviews. The fixed tuning split, overlapping linguistic screens and exploratory selection of examples further limit generalization. Exact duplicate removal still leaves related fragments. The same-rank DoRA diagnostic remains an open control.

**What changed during implementation.** A row-level split initially placed 71 identical texts on both sides of the tuning boundary. Checking the actual strings exposed this before the final grid. Swapping same-label singleton rows preserved the class counts. An interrupted first comparison was discarded. Recording code and data hashes, prediction IDs and selection decisions made the retained experiment auditable.

**What the experiments taught us.** Equal adapter counts did not equalize runtime. The ranking on the tuning split also failed to predict the held-out winner. Both observations argue for reporting measured cost and keeping the final examples outside model selection. More seeds and interleaved run order would improve the precision of the next comparison.

### Conclusion

The low-budget depth schedules each gained one correct decision per seed on average, but individual seed effects changed sign. Low-budget late-heavy LoRA is a reasonable cost-conscious choice on this task. High-budget DoRA achieved the largest observed accuracy and F1 if those outcomes take priority. Its mean accuracy improvement over low-budget DoRA was only one net additional correct decision across three seeds. Replication with more seeds, randomized run order, another task and a same-rank DoRA diagnostic would help distinguish stable allocation effects from ordinary variation.

<!-- page -->

## 6. References

[1] Hu, E. J., et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR.

[2] Zhang, Q., et al. (2023). [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512). ICLR.

[3] Liu, S.-Y., et al. (2024). [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353). ICML. Appendix A.8, Table 15.

[4] Liu, Y., et al. (2019). [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692). arXiv:1907.11692.

[5] Socher, R., et al. (2013). [Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank](https://aclanthology.org/D13-1170/). EMNLP, pp. 1631–1642.

[6] Wang, A., et al. (2019). [GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding](https://arxiv.org/abs/1804.07461). ICLR.

### Reproducibility resources

The [project repository](https://github.com/3087577508/roberta-lora-dora-sst2) contains the executed notebook, code, split indices, per-step histories, measured outcomes and row-level predictions. The model and dataset records below identify the exact revisions.

[FacebookAI RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) revision e2da8e2f811d1448a5b465c236feacd80ffbac7b.

[NYU MLL GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c.

[Hugging Face PEFT](https://github.com/huggingface/peft/tree/v0.17.1) version 0.17.1 implements both adapters.
