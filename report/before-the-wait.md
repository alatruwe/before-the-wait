# Before the wait: does a model's inside forecast a reconsideration marker earlier than the outside does?

*Draft in progress, 2026-12-30.*

## Abstract

Reading a model's chain of thought is a leading proposal for monitoring it. That only works if the text keeps up with the process behind it. We test this for one behavior in one small model: re-evaluation markers such as "wait" in a reasoning trace.

We have DeepSeek-R1-Distill-Qwen-1.5B solve math problems and ask, in a pre-registered design, whether a linear probe on the model's middle layers forecasts an upcoming marker better than a classifier given everything visible outside, from 2 to 40 tokens ahead.

The probe has a small edge at 6–10 tokens, a smaller one at 2–5, and nothing conclusive further back. Against a stronger classifier built on a larger sibling model, the edge at 6–10 disappears: a capable classifier gets the same information from the outside.

A hand audit also finds that only 13 of 100 markers are followed by a visible change in the reasoning: the marker itself is rarely a sign of reconsideration. Relying only on marker counts is not a strong enough proxy for the model's reconsideration.

## 1. Introduction

As part of an earlier project, we developed a tool, [FrictionMap](https://github.com/alatruwe/frictionmap), which gives file-level friction observability in AI coding sessions (developed on Claude Opus 4.6). Among other proxies, it measures re-evaluation patterns in extended thinking traces and it treats lexical markers in thinking blocks as evidence of an internal state: the model is struggling here.\
In specific cases, it has been shown that an internal state may drive behavior without being reflected in the text of the thinking traces [[1]](#ref-1) and that raises the question: is the marker the first sign, or is something visible earlier inside?

In language models generally, we know hidden states carry information about tokens several steps ahead [[2]](#ref-2), and on DeepSeek-R1-Distill-Qwen-1.5B, prior work already showed that, one token before a "wait",  the inside looks different from similar positions where no "wait" follows [[3]](#ref-3).\
What has not been tested, though, is how far back the inside looks different and whether the internal state tells more about a "wait" coming than an outside classifier would.\
These are the questions we are asking here: does a linear probe on the model's middle layers forecast a marker better than an outside classifier given everything visible, and if so, how far back?

In this pre-registered experiment, we have DeepSeek-R1-Distill-Qwen-1.5B solve GSM8K problems and we track where markers appear in the reasoning. We train two classifiers; one probe that reads the inside, the other one reads everything visible, to answer the question: is a marker coming? We then test them on four token bands: 2–5, 6–10, 11–20 and 21–40 tokens before the marker.

![Figure 1](figures/fig1_setup.png)

**Figure 1.** At a position t before a marker, three classifiers answer the same question: is a marker coming in this band? The probe reads the 1.5B model's own state at one middle layer. The outside classifier reads everything visible up to t. The stronger classifier, used for band 6–10 only, reads the state of a larger sibling model given the same tokens.

We find that at 6–10 tokens before the marker, the probe predicts the marker slightly better than the outside classifier, just under the size we had set in advance as meaningful. At 2–5 tokens the edge is real but smaller than that size, and beyond 10 tokens our data is inconclusive.\
Since we built the outside classifier, a positive result could also mean our classifier is not strong enough. So we run a second test against a stronger classifier (using a larger sibling model) and find that the probe and the stronger classifier are even. For this model and this behavior, a capable classifier can get the same information from the outside.

Finally, we consider the meaning of the markers: a hand audit of 100 markers finds that only 13 are followed by a visible change in the reasoning. Most markers are not followed by any visible change, which questions reading a marker by itself as a sign of struggle.

## 2. Related work

Recent work asks whether a model's internal state holds something its text does not show. In a study of emotion concepts in Claude Sonnet 4.5, steering an internal representation changed the model's behavior, in some cases with no visible sign in its reasoning [[1]](#ref-1). Yuan et al. train a linear probe on hidden states to predict whether a reasoning trace is correct. They find a 0.197 gap between a probe on the first reasoning step alone and a classifier on the surface text (0.787 vs 0.590 AUROC) [[4]](#ref-4). In our experiment, we decided in advance how much better the probe must be for the difference to matter, and we set our bar at about a quarter of this gap.

A second line of work shows that hidden states carry information about tokens that are not written yet. Pal et al. show that a single hidden state in GPT-J-6B can be used to predict tokens two or more positions ahead [[2]](#ref-2). Wu et al. ask why this happens: either the model computes features now that only become useful later, or the features that are useful now are also the ones that help later [[5]](#ref-5). Both studies are about tokens in general, and here we ask about one specific event in a reasoning trace.

A third line studies reflection and backtracking inside reasoning models. Zhu et al. find that hidden states separate reflective from non-reflective contexts [[3]](#ref-3). Venhoff et al. find linear directions for backtracking and for expressions of uncertainty in three DeepSeek-R1-Distill models [[6]](#ref-6), and Ward et al. find a backtracking direction that is already present in the base model [[7]](#ref-7). Closest to our marker, Troitskii et al. find features in DeepSeek-R1-Distill-Llama-8B that raise or lower the probability of a "wait" token [[8]](#ref-8). These studies go on to steer the behavior with what they find. They do not measure how far ahead it can be read, and they do not compare it with a classifier reading the outside.

Finally, Yan et al. find a direction that separates reflection steps from the others, and their results suggest that reflection is regulated by the model's uncertainty [[9]](#ref-9). Part of that uncertainty is visible in the model's output distribution. This is why our outside classifier is given the output uncertainty on top of the text.

Taken together, the inside looks different around a reflection marker, and hidden states carry information about what comes next. What had not been measured, and what we do here, is whether the inside forecasts a marker several tokens ahead better than a classifier given everything visible.

## 3. Method

### 3.1 Pre-registration

The design was frozen at tag `prereg-freeze` (commit `8ca3ebe`, 2026-10-24), before any probe or rival existed. Before the freeze, data was touched only to generate pilot traces, count markers, read traces, and measure the model's own next-token probabilities one token before a marker. The frozen document fixes the model, the data, the labels, the examples, the probe, the rival, the decision rule and the analyses that follow from each outcome.

Where the frozen text was silent on an implementation detail, the detail was decided and dated before the data it concerns existed. These decisions are D15 to D25 in `methodology/decisions.md` and are listed in Appendix A. The deviations log is empty.

### 3.2 Model and data

The model is DeepSeek-R1-Distill-Qwen-1.5B (revision `ad9f0ae0`), run in half precision on an Apple M4 Pro. It was given 320 problems drawn at random (seed 20261018) from the 1,319 problems of the GSM8K test split, with the pilot's problems excluded. Each problem was presented with no system prompt and the instruction to reason step by step and box the final answer. One trace was sampled per problem at temperature 0.6 and top-p 0.95, with at most 4,096 new tokens.

The number of traces was computed, not chosen: it is the smallest count that gives every band the minimum number of test onsets (section 3.7) under the pilot's rates, plus a 20% margin.

A trace was excluded if it looped, meaning a window of 30 consecutive generated tokens occurred three or more times verbatim. This removed 28 traces and left 292. Twenty traces that reached the length cap without looping were kept. The model's boxed answer was correct on 241 of the 292 kept traces (0.825).

The 292 problems were split by problem (seed 20261019) into 146 for training, 44 for validation and 102 for test.

### 3.3 Labels

Labels come from the FrictionMap v1 marker lexicon, 13 phrases, copied unchanged from that project at a pinned commit: *actually, wait, hmm, "no,", let me reconsider, on second thought, scratch that, hold on, reconsidering, i was wrong, let me think, now I'm realizing, however*. The lexicon's regular expression was applied to the reasoning text of each trace.

The first match in a paragraph is an **onset**. Later matches in the same paragraph merge into it. Paragraphs are the model's own, separated by blank lines. The kept traces contain 3,344 matches and 2,519 onsets, 806 of them in the test split. "Wait" accounts for 71.3% of onsets.

The label is therefore the emission of a marker. Whether a marker corresponds to a reconsideration is a separate question, measured by the audit in section 4.3.

### 3.4 Examples

An example is one token position. For each position the distance to the next onset is counted in tokens. A position is a positive for a band if its distance falls in that band (2–5, 6–10, 11–20 or 21–40) and no other match lies between it and the onset.

A negative is a position with no marker of any kind in the next 100 tokens. Positions 41 to 100 tokens before an onset are excluded from both classes. Each positive is paired with two negatives whose token is of the same kind (newline, period, comma, other punctuation, digit, word, other), taken from the same trace when one is available. Without this matching, any classifier could score well by detecting the end of a sentence.

Table 1 gives the counts. The probe and every rival use exactly these examples.

**Table 1. Examples per band: positives / negatives.**

| Band | Train | Validation | Test | Test onsets |
|---|---|---|---|---|
| 2–5 | 4,955 / 9,910 | 1,820 / 3,640 | 3,191 / 6,382 | 794 |
| 6–10 | 6,028 / 12,056 | 2,164 / 4,328 | 3,861 / 7,722 | 762 |
| 11–20 | 11,623 / 23,246 | 4,134 / 8,268 | 7,453 / 14,906 | 726 |
| 21–40 | 21,656 / 43,312 | 7,776 / 15,552 | 13,907 / 27,814 | 661 |

Hidden states were extracted with a second pass of the model over the stored token ids, never over re-tokenized text, at 206,989 positions and all 28 layers.

### 3.5 The probe

For each band and each of layers 1 to 27, a logistic regression with L2 regularization was fitted on the layer's state at the token, standardized with training statistics. The regularization strength was taken from a grid of five values. For each band, the layer and strength with the highest validation AUROC were chosen and then scored on test once. Layer 28, the state the output is computed from, was withheld from the probe and given to the rival.

### 3.6 The combined rival (the outside classifier)

The rival is one logistic regression per band on four groups of features, all computed from tokens up to the position and nothing later:

- **Text:** TF-IDF over n-grams of the preceding token ids.
- **Visible uncertainty:** the entropy of the model's next-token distribution at the position, and its mean and maximum over the previous 16 tokens.
- **Output state:** the layer-28 hidden state, 1,536 values.
- **Position:** the token index, tokens since the previous onset, and tokens since the last paragraph break.

It was trained on the same training examples and tuned on the same validation set over a grid of text window, n-gram range and regularization strength. Table 2 gives the chosen settings.

**Table 2. Chosen probe and rival per band, with validation AUROC.**

| Band | Probe layer | Probe C | Probe AUROC | Rival window | Rival n-grams | Rival C | Rival AUROC |
|---|---|---|---|---|---|---|---|
| 2–5 | 19 | 0.001 | 0.9177 | 16 | 1–3 | 0.001 | 0.8993 |
| 6–10 | 18 | 0.001 | 0.8527 | 32 | 1–3 | 0.0001 | 0.8350 |
| 11–20 | 19 | 0.0001 | 0.7732 | 64 | 1–3 | 0.0001 | 0.7645 |
| 21–40 | 19 | 0.0001 | 0.6968 | 64 | 1–3 | 0.0001 | 0.6824 |

### 3.7 Decision rule

The measure is the **lift**: probe AUROC minus rival AUROC on a band's test examples. Its uncertainty is a 98.75% interval (95% corrected for four bands) from 10,000 paired bootstrap resamples of whole test problems.

The bar δ = 0.05 is the smallest lift treated as worth caring about. It is about a quarter of the one published gap between a probe and a text classifier (section 2), which was measured against a weaker classifier than ours. Each band receives one of three verdicts:

| Verdict | Condition |
|---|---|
| Positive | interval entirely above 0 and reaching δ |
| Null | interval entirely below δ |
| Inconclusive | interval includes 0 and reaches δ |

A null is reachable only with enough events. The minimum, computed before the run, is 555 test onsets per band; all four bands exceed it (Table 1). Verdicts at δ = 0.03 and 0.08 are reported as secondary.

### 3.8 Checks before the verdicts

- **Gate.** One token before a marker, the model's own output probabilities separate the classes with AUROC 0.946 on validation. The best probe at that distance reaches 0.960 (layer 27), inside the registered window around the model's own figure. This is a wiring check, not a hypothesis.
- **Shuffled labels.** Probes refitted on permuted training labels score 0.514, 0.538, 0.505 and 0.512 on test, inside the registered 0.45 to 0.55.

### 3.9 Analyses conditional on a positive band

Two analyses were registered to run only if a band was positive.

- **A stronger classifier.** For each positive band, the hidden states of DeepSeek-R1-Distill-Qwen-7B reading the same token ids, with the probe's recipe, every layer eligible, chosen on validation (D24). The registered claim has two levels: level 1, the probe beats the combined rival; level 2, it also beats this classifier.
- **A hand audit.** One hundred test onsets drawn at random (seed 20261020), each labeled real or false by one person, Adeline, before any per-onset probe score was viewed. A marker is **real** if the trace changes what it held just before the marker, visibly, in the marker's paragraph or the two that follow; a re-check that confirms is false (D23). A registered follow-up comparing probe scores before real and false markers required at least 20 of each.

## 4. Results

### 4.1 Probe against the combined rival

**Table 3. Confirmatory verdicts on test.**

| Band | Probe | Rival | Lift | 98.75% interval | Verdict at δ = 0.05 | Predicted before any probe existed |
|---|---|---|---|---|---|---|
| 2–5 | 0.931 | 0.905 | +0.026 | +0.011 to +0.045 | null | positive |
| 6–10 | 0.868 | 0.823 | +0.045 | +0.022 to +0.076 | positive | positive, smaller lift |
| 11–20 | 0.801 | 0.770 | +0.031 | −0.002 to +0.068 | inconclusive | inconclusive |
| 21–40 | 0.730 | 0.709 | +0.021 | −0.019 to +0.067 | inconclusive | null |

Band 6–10 is positive: its interval excludes zero and reaches δ. Its point lift, +0.045, is below δ = 0.05. Band 2–5 is a null of the "real but under δ" kind: its interval lies entirely above zero and entirely below δ. For the two far bands the data cannot tell.

At δ = 0.03, bands 2–5 and 6–10 are positive and the far bands inconclusive. At δ = 0.08, all four are null.

![Figure 2](figures/fig2_verdicts.png)

**Figure 2.** Lift of the probe over each classifier on test, with its 98.75% interval. The first four rows are the confirmatory verdicts (Table 3); the last row is the stronger-classifier test of section 4.2 (Table 4). Drawn from `results/verdicts.csv` and `results/stronger_rival.csv`.

### 4.2 Probe against the stronger classifier

The 7B classifier was fitted for band 6–10 only. Its best layer on validation was 19 (AUROC 0.857).

**Table 4. Band 6–10 on test: the 1.5B probe against the 7B classifier.**

| Probe (1.5B, layer 18) | 7B classifier (layer 19) | Lift | 98.75% interval | Verdict at δ = 0.05 |
|---|---|---|---|---|
| 0.868 | 0.871 | −0.002 | −0.010 to +0.006 | null |

The verdict is null at 0.05, 0.03 and 0.08. Claim level 2 does not hold. This comparison scored the band's test examples a second time, as registered; the frozen probe's score reproduced exactly.

### 4.3 The audit

Of the 100 audited onsets, 13 were real and 87 false: a precision of 0.13 (95% interval 0.054 to 0.217, bootstrap over the 53 problems sampled). No item was flagged as a close call or as a lexicon mis-hit. The 13 real markers come from 9 problems.

The follow-up comparing probe scores before real and false markers was not run: it required 20 real markers.

## 5. Exploratory analyses

These were registered as exploratory. They carry no verdict. Their settings were fixed after the results above were known (D25), which is the registered order.

**Each rival group alone.** Table 5 scores each feature group of the rival by itself.

**Table 5. Exploratory. Test AUROC of each rival group alone.**

| Band | Text | Entropy | Output state | Position | Combined rival |
|---|---|---|---|---|---|
| 2–5 | 0.748 | 0.562 | 0.908 | 0.704 | 0.905 |
| 6–10 | 0.721 | 0.539 | 0.828 | 0.698 | 0.823 |
| 11–20 | 0.697 | 0.534 | 0.756 | 0.667 | 0.770 |
| 21–40 | 0.654 | 0.526 | 0.674 | 0.615 | 0.709 |

In the two near bands the output state alone scores slightly above the combined rival. The probe's lift over the output state alone at band 6–10 is +0.041 (+0.031 to +0.051).

**Exact distance.** Slicing each band's probes by exact distance, the lift at the chosen layer is above zero at every distance from 2 to 40, between +0.038 and +0.052 across band 6–10, and falling to +0.002 at distance 35. In all four bands, probes on layers 1 to 10 score below the rival on average. The probe and the rival both change at the band boundaries, so a step in the curve at 5→6, 10→11 or 20→21 may be that change.

![Figure 3](../results/exploratory/a1_curve.png)

**Figure 3.** Exploratory. Test AUROC at each exact distance, for each band's chosen probe (solid) and its frozen rival (dashed). Dotted vertical lines mark the band boundaries. The layer-by-distance heat maps are in `results/exploratory/`.

**Same-trace negatives.** Removing the negatives borrowed from other traces changes each band's lift by at most 0.002.

**Paragraph position.** Positive positions sit later in their paragraph than their matched negatives: a median of 31 to 40 tokens after the last paragraph break, against 22 or 23. In the two near bands about 73% of positives lie in the paragraph before the onset's own.

**Per-trace pages.** Ten test traces (seed 20261021) are rendered with the four probes' scores at every reasoning token in `results/exploratory/traces/`.

## 6. Discussion

*To be written.*

## 7. Limitations

- One model, one dataset, and a label that is mostly one word.
- The audit has one labeler, who knew which band was positive.
- The audit's definition counts only a visible change within two paragraphs.
- The probe, the rival and the 7B classifier each chose the smallest regularization value in the grid in some bands, including the 7B classifier and the rival at band 6–10.
- The combined rival scored slightly below its own output-state group in the two near bands.
- The 7B classifier comes from the same family and teacher as the 1.5B.
- Negatives were matched on token kind, not on position within a paragraph.
- Lexicon recall was not measured.

## Statements

Reproducibility. Code, traces, labels, the audit sheet and all result files are in the repository. Model weights and hidden states are rebuilt by the scripts.

## References

1. <a id="ref-1"></a>Sofroniew et al. (2026). *Emotion Concepts and their Function in a Large Language Model*. Transformer Circuits Thread. [transformer-circuits.pub/2026/emotions](https://transformer-circuits.pub/2026/emotions/index.html)
2. <a id="ref-2"></a>Pal, Sun, Yuan, Wallace and Bau (2023). *Future Lens: Anticipating Subsequent Tokens from a Single Hidden State*. [arXiv:2311.04897](https://arxiv.org/abs/2311.04897)
3. <a id="ref-3"></a>Zhu, Jiang, Khalili and Zhu (2025). *From Emergence to Control: Probing and Modulating Self-Reflection in Language Models*. [arXiv:2506.12217](https://arxiv.org/abs/2506.12217)
4. <a id="ref-4"></a>Yuan, Su, Zhang, Nian and Zhao (2026). *Hidden Error Awareness in Chain-of-Thought Reasoning: The Signal Is Diagnostic, Not Causal*. [arXiv:2605.09502](https://arxiv.org/abs/2605.09502)
5. <a id="ref-5"></a>Wu, Morris and Levine (2024). *Do language models plan ahead for future tokens?* [arXiv:2404.00859](https://arxiv.org/abs/2404.00859)
6. <a id="ref-6"></a>Venhoff, Arcuschin, Torr, Conmy and Nanda (2025). *Understanding Reasoning in Thinking Language Models via Steering Vectors*. [arXiv:2506.18167](https://arxiv.org/abs/2506.18167)
7. <a id="ref-7"></a>Ward, Lin, Venhoff and Nanda (2025). *Reasoning-Finetuning Repurposes Latent Representations in Base Models*. [arXiv:2507.12638](https://arxiv.org/abs/2507.12638)
8. <a id="ref-8"></a>Troitskii, Pal, Wendler, McDougall and Nanda (2025). *Internal states before wait modulate reasoning patterns*. [arXiv:2510.04128](https://arxiv.org/abs/2510.04128)
9. <a id="ref-9"></a>Yan, Sun, Liu and Weng (2025). *ReflCtrl: Controlling LLM Reflection Efficiently via Representation Engineering*. [arXiv:2512.13979](https://arxiv.org/abs/2512.13979)

## Appendix A. Decisions made after the freeze

Each was recommended in a planning session, decided by Adeline, and dated before the data it concerns existed. Full text and reasons are in `methodology/decisions.md`.

| ID | Date | What it fixed |
|---|---|---|
| D15 | 2026-11-13 | Where post-freeze data contact is recorded |
| D16 | 2026-11-13 | The per-band flag for too few onsets after generation |
| D17 | 2026-11-13 | No top-up of traces if a band is short |
| D18 | 2026-11-14 | Dropping unmatched positives if negatives of a kind run out (never triggered) |
| D19 | 2026-11-14 | The rival's entropy uses the raw output distribution |
| D20 | 2026-11-14 | The rival's look-back windows count the prompt |
| D21 | 2026-11-14 | The rival's implementation details, each chosen not to handicap it |
| D22 | 2026-11-15 | The verdict procedure: interval method, seeds, resampling unit |
| D23 | 2026-11-15, final 2026-11-19 | The audit procedure |
| D24 | 2026-11-21 | The stronger classifier: layers, verdict rule, second test scoring |
| D25 | 2026-11-21 | How each exploratory analysis is computed |

D25 was decided after the confirmatory verdicts, the audit and the stronger-classifier result were known. That is the order the pre-registration sets for exploratory work.
