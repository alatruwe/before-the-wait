# Before the wait: does a model's inside forecast a reconsideration marker earlier than the outside does?

*Draft in progress, 2027-01-01.*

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

We froze the design before any probe or outside classifier existed. \
The [pre-registration](https://github.com/alatruwe/before-the-wait/blob/main/methodology/pre-registration.md) fixes the model, the data, the labels, the examples, the probe, the outside classifier, the decision rule and the analyses that follow from each outcome.\
Before the freeze, we touched data only to generate pilot traces, count markers, read traces, and measure the model's own next-token probabilities one token before a marker.

Any implementation detail not in the design was added and dated in a decision log, before running the corresponding step. These decisions are recorded in Appendix A.\
A deviation log was created to track any change from the initial design. Nothing was changed, so this log is empty.

### 3.2 Model and data

We use DeepSeek-R1-Distill-Qwen-1.5B. We give it 320 problems drawn at random from the 1,319 problems of the GSM8K test split, leaving out the problems used in the pilot. We sample one trace per problem at temperature 0.6 and top-p 0.95, with at most 4,096 new tokens.

We [computed](https://github.com/alatruwe/before-the-wait/blob/main/results/count_calculations.md) the number of traces from the pilot. It is the smallest number expected to give every band at least 555 test onsets, plus a 20% margin.

We exclude a trace if it loops, meaning that a window of 30 consecutive generated tokens occurs three or more times word for word. This removes 28 traces and leaves 292. We keep twenty traces that reach the length cap without looping. The model's final answer is correct on 241 of the 292 kept traces (0.825).

We split the 292 problems by problem into 146 for training (50%), 44 for validation (15%) and 102 for test (35%).

### 3.3 Labels

Our labels come from the [FrictionMap v1 marker lexicon](https://github.com/alatruwe/frictionmap/blob/main/project_design/HOW_IT_WORKS.md#the-signal-set). It has 13 phrases, and we copied it unchanged from that project: *actually, wait, hmm, "no,", let me reconsider, on second thought, scratch that, hold on, reconsidering, i was wrong, let me think, now I'm realizing, however*. We apply the lexicon's regular expression to the reasoning text of each trace.

We call the first match in a paragraph an **onset**. Later matches in the same paragraph merge into it. Paragraphs are the model's own, separated by blank lines. The kept traces contain 3,344 matches and 2,519 onsets, 806 of them in the test split. "Wait" accounts for 71.3% of onsets.

So the label is the appearance of a marker. Whether a marker corresponds to a reconsideration is a separate question, and the audit in section 4.3 measures it.

### 3.4 Examples

An example is one token position. For each position, we count the distance to the next onset in tokens. A position is a positive for a band if its distance falls in that band (2–5, 6–10, 11–20 or 21–40) and no other match lies between it and the onset.

A negative is a position with no marker of any kind in the next 100 tokens. We exclude positions 41 to 100 tokens before an onset from both classes. We pair each positive with two negatives whose token is of the same kind (newline, period, comma, other punctuation, digit, word, other), taken from the same trace when one is available. Without this matching, any classifier could score well by detecting the end of a sentence.

Table 1 gives the counts. The probe and every classifier we compare it with use exactly these examples.

**Table 1. Examples per band: positives / negatives.**

| Band | Train | Validation | Test | Test onsets |
| --- | --- | --- | --- | --- |
| 2–5 | 4,955 / 9,910 | 1,820 / 3,640 | 3,191 / 6,382 | 794 |
| 6–10 | 6,028 / 12,056 | 2,164 / 4,328 | 3,861 / 7,722 | 762 |
| 11–20 | 11,623 / 23,246 | 4,134 / 8,268 | 7,453 / 14,906 | 726 |
| 21–40 | 21,656 / 43,312 | 7,776 / 15,552 | 13,907 / 27,814 | 661 |

We extract hidden states with a second pass of the model over the stored token ids, never over re-tokenized text, at 206,989 positions and all 28 layers.

### 3.5 The probe

For each band and each of layers 1 to 27, we fit a logistic regression with L2 regularization on the layer's state at the token, standardized with training statistics. The regularization strength comes from a grid of five values. For each band, we choose the layer and strength with the highest validation AUROC, and we score that probe on test once. We leave out layer 28, because the output is computed from it.

### 3.6 The outside classifier

The outside classifier is one logistic regression per band. It gets four groups of inputs, all computed from the tokens up to the position and nothing later:

- **Text:** TF-IDF over n-grams of the preceding token ids.
- **Visible uncertainty:** the entropy of the model's next-token distribution at the position, and its mean and maximum over the previous 16 tokens.
- **Output state:** the layer-28 hidden state, 1,536 values.
- **Position:** the token index, tokens since the previous onset, and tokens since the last paragraph break.

We train it on the same training examples and tune it on the same validation set, over a grid of text window, n-gram range and regularization strength. Table 2 gives the settings we chose.

**Table 2. Chosen probe and outside classifier per band, with validation AUROC. Settings chosen on validation; test results are in Table 3.**

| Band | Probe layer | Probe strength (C) | Probe AUROC | Classifier window | Classifier n-grams | Classifier strength (C) | Classifier AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2–5 | 19 | 0.001 | 0.9177 | 16 | 1–3 | 0.001 | 0.8993 |
| 6–10 | 18 | 0.001 | 0.8527 | 32 | 1–3 | 0.0001 | 0.8350 |
| 11–20 | 19 | 0.0001 | 0.7732 | 64 | 1–3 | 0.0001 | 0.7645 |
| 21–40 | 19 | 0.0001 | 0.6968 | 64 | 1–3 | 0.0001 | 0.6824 |

### 3.7 Decision rule

We measure the **lift**: probe AUROC minus outside classifier AUROC on a band's test examples. We measure its uncertainty with a paired bootstrap: we resample whole test problems 10,000 times and recompute the lift each time. We report the 98.75% interval, which is 95% corrected for four bands.

The bar δ = 0.05 is how much better the probe must be for the difference to matter. We set it at about a quarter of the gap Yuan et al. find between a probe and a classifier on the surface text [[4]](#ref-4). Their text classifier is weaker than our outside classifier, so we expect a smaller gap here. Each band receives one of three verdicts:

| Verdict | Condition | Example |
| --- | --- | --- |
| Positive | interval entirely above 0 and reaching δ | `  0  ├────δ──┤` |
| Null | interval entirely below δ | `  0 ├──┤  δ   ` |
| Inconclusive | interval includes 0 and reaches δ | `├─0───────δ─┤ ` |

A null is only reachable with enough events. We computed the minimum before the run: 555 test onsets per band. All four bands exceed it (Table 1). We report the verdicts at δ = 0.03 and 0.08 as secondary.

### 3.8 Checks before the verdicts

- **Gate.** One token before a marker, the model's own output probabilities separate the two classes with AUROC 0.946 on validation. Our best probe at that distance reaches 0.960 (layer 27), inside the registered window around the model's own score. This checks the wiring. It is not a hypothesis.
- **Shuffled labels.** When we refit the probes on shuffled training labels, they score 0.514, 0.538, 0.505 and 0.512 on test, inside the registered range of 0.45 to 0.55.

### 3.9 Analyses conditional on a positive band

We registered two analyses that run only if a band is positive.

- **A stronger classifier.** For each positive band, we take the hidden states of DeepSeek-R1-Distill-Qwen-7B reading the same token ids and build a classifier on them with the probe's recipe. Every layer is eligible, and we choose on validation (D24). The registered claim has two levels. At level 1, the probe beats the outside classifier. At level 2, it also beats this stronger classifier.
- **A hand audit on meaning.** We draw one hundred test onsets at random. A single annotator, the author, labels each one as a reconsideration or not, before viewing any per-onset probe score. We count a marker as a **reconsideration** if the trace changes what it held just before the marker, visibly, in the marker's paragraph or the two that follow. A re-check that confirms is not a reconsideration. A registered follow-up comparing probe scores before the two kinds of markers needs at least 20 of each.

## 4. Results

### 4.1 Probe against the outside classifier

In the experiment design, before building the probe and classifier, we predicted positive results for band 2–5 and band 6–10, an inconclusive result for band 11–20 and a null result for band 21–40.

We found band 6–10 positive. Its interval is entirely above zero and reaches δ. Its point lift, +0.045, is below δ = 0.05. Band 2–5 is null. Its interval is entirely above zero and entirely below δ, so the lift is real and smaller than the bar. For the two far bands, the data cannot tell. Figure 2, at the end of section 4.2, shows these intervals.

At δ = 0.03, bands 2–5 and 6–10 are positive and the far bands are inconclusive. At δ = 0.08, all four are null.

**Table 3. Confirmatory verdicts on test. Lift is probe AUROC minus outside classifier AUROC.**

| Band | Probe | Outside classifier | Lift | 98.75% interval | Verdict at δ = 0.05 | Predicted |
| --- | --- | --- | --- | --- | --- | --- |
| 2–5 | 0.931 | 0.905 | +0.026 | +0.011 to +0.045 | null | positive |
| 6–10 | 0.868 | 0.823 | +0.045 | +0.022 to +0.076 | positive | positive, smaller lift |
| 11–20 | 0.801 | 0.770 | +0.031 | −0.002 to +0.068 | inconclusive | inconclusive |
| 21–40 | 0.730 | 0.709 | +0.021 | −0.019 to +0.067 | inconclusive | null |

### 4.2 Probe against the stronger classifier

We fit the 7B classifier for the only positive band (6–10). Its best layer on validation is 19 (AUROC 0.857).

The verdict is null at 0.05, 0.03 and 0.08. The probe beats the outside classifier (level 1 of our claim) but not the stronger classifier (level 2). A larger model reading the same text does as well as the probe. This comparison scores the band's test examples a second time, as registered. The frozen probe's score reproduces exactly.

**Table 4. Band 6–10 on test: the 1.5B probe against the 7B classifier. Lift before rounding.**

| Probe (1.5B, layer 18) | 7B classifier (layer 19) | Lift | 98.75% interval | Verdict at δ = 0.05 |
| --- | --- | --- | --- | --- |
| 0.868 | 0.871 | −0.002 | −0.010 to +0.006 | null |

![Figure 2](figures/fig2_verdicts.png)

**Figure 2.** Lift of the probe over each classifier on test, with its 98.75% interval. The first four rows are the confirmatory verdicts (Table 3); the last row is the stronger-classifier test of section 4.2 (Table 4). The numbers are in [`results/verdicts.md`](https://github.com/alatruwe/before-the-wait/blob/main/results/verdicts.md) and [`results/stronger_rival.md`](https://github.com/alatruwe/before-the-wait/blob/main/results/stronger_rival.md).

### 4.3 The audit

Of the 100 audited onsets, 13 are judged reconsiderations and 87 are not. That is a precision of 0.13 (95% interval 0.054 to 0.217, bootstrap over the 53 problems sampled) for the lexicon as a detector of reconsideration. \
We flagged no item as a close call or as a lexicon mis-hit (the phrase matched inside another word or is not used to question anything, example "wait" in "waiting", "I'll wait"). The 13 reconsiderations come from 9 problems. So what the probe forecasts is the marker, not a reconsideration.

We did not run the follow-up comparing probe scores before the two kinds of markers. It needed 20 reconsiderations.

## 5. Exploratory analyses

The analyses below help read that result: where the outside classifier's score comes from, how the lift changes with distance, and whether the result depends on how we chose the negatives. We registered them as exploratory. They carry no verdict. We fixed their settings after the results above were known.

**Each group of inputs alone.** \
The outside classifier is given four kinds of information at once: the text, the entropy, the output state and the position. Its score is one number for all four together, so it does not show how much each of them carries by itself. \
Table 5 scores each group of inputs of the outside classifier by itself.

**Table 5. Exploratory. Test AUROC of each group of inputs alone.**

| Band | Text | Entropy | Output state | Position | All four together |
| --- | --- | --- | --- | --- | --- |
| 2–5 | 0.748 | 0.562 | 0.908 | 0.704 | 0.905 |
| 6–10 | 0.721 | 0.539 | 0.828 | 0.698 | 0.823 |
| 11–20 | 0.697 | 0.534 | 0.756 | 0.667 | 0.770 |
| 21–40 | 0.654 | 0.526 | 0.674 | 0.615 | 0.709 |

In the two near bands, the output state alone scores slightly above the full outside classifier. At band 6–10, the probe's lift over the output state alone is +0.041 (+0.031 to +0.051). Against the text alone, it is +0.147 (+0.116 to +0.177), about three times its lift over the full outside classifier. The settings of each classifier are in [the exploratory summary](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/summary.md#2-each-rival-group-alone).

![Figure 3](figures/fig3_inputs.png)

**Figure 3.** Exploratory. Test AUROC per band for the probe (blue), the outside classifier with all four groups of inputs (black), and each group of inputs alone (grey). Bars start at 0.5, the score of a classifier with no skill. The numbers are those of Table 5 and Table 3.

**Exact distance.** \
A band pools several distances, so its lift could come from only some of them. \
We slice each band's probes by exact distance. At the chosen layer, the lift is above zero at every distance from 2 to 40. It is between +0.038 and +0.052 across band 6–10, and it falls to +0.002 at distance 35. \
In all four bands, probes on layers 1 to 10 score below the outside classifier on average. The probe and the outside classifier both change at the band boundaries, so a step in the curve at 5→6, 10→11 or 20→21 may come from that change. The numbers at every distance are in [the exploratory summary](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/summary.md#1-exact-distance-curve).

![Figure 4](../results/exploratory/a1_curve.png)

**Figure 4.** Exploratory. Test AUROC at each exact distance, for each band's chosen probe (solid) and its frozen outside classifier (dashed). Dotted vertical lines mark the band boundaries. The layer-by-distance heat maps are in the repository, one per band: [2–5](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/a1_heatmap_2-5.png), [6–10](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/a1_heatmap_6-10.png), [11–20](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/a1_heatmap_11-20.png), [21–40](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/a1_heatmap_21-40.png).

**Same-trace negatives.** \
When a trace has too few suitable negatives, we take them from another trace. A classifier could then separate positives from negatives just by telling the two problems apart, which has nothing to do with the marker. When we remove the negatives borrowed from other traces, each band's lift changes by at most 0.002. Few negatives are borrowed: 28 in band 2–5, 68 in band 6–10, 641 in band 11–20 and 2,254 in band 21–40 (8%). The numbers per band are in [the exploratory summary](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/summary.md#7-same-trace-only-negatives).

**Paragraph position.** \
We match each negative to its positive on the kind of token: a period with a period, a word with a word. We do not match on how far into its paragraph the token is. Markers often open a paragraph: the model finishes a paragraph, starts a new one, and writes "Wait". So the positions just before a marker tend to sit late in a paragraph, near its end. Negatives can be anywhere. A classifier could then pick up "a paragraph is about to end" and use it as a stand-in for "a marker is coming". \
Positive positions sit later in their paragraph than their matched negatives: a median of 31 to 40 tokens after the last paragraph break, against 22 or 23. In the two near bands, about 73% of positives lie in the paragraph before the onset's own. The outside classifier is given the number of tokens since the last paragraph break (section 3.6), so it can use this difference too. The numbers per band are in [the exploratory summary](https://github.com/alatruwe/before-the-wait/blob/main/results/exploratory/summary.md#5-where-each-band-falls-relative-to-paragraph-breaks).

**Per-trace pages.** \
The scores above are averages over thousands of positions. To show the probes along single traces, we render ten test traces with the four probes' scores at every reasoning token. On each page, a score above zero means the probe expects a marker in its band, and orange lines mark the onsets: [01](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_01.html), [02](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_02.html), [03](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_03.html), [04](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_04.html), [05](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_05.html), [06](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_06.html), [07](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_07.html), [08](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_08.html), [09](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_09.html), [10](https://alatruwe.github.io/before-the-wait/results/exploratory/traces/trace_10.html).

## 6. Discussion and future work

We asked whether the inside of a model forecasts a marker better than the outside does. For this model and this marker, the answer is: the probe does slightly better than our outside classifier, with a positive verdict only at 6–10 tokens. A larger model reading the same text does as well as the probe. And the marker itself is rarely a reconsideration.

Against the outside classifier, the probe has a small lead. At 6–10 tokens the verdict is positive, with a point lift just under the bar we had set. At 2–5 tokens the lift is real and smaller than the bar. Beyond 10 tokens, the data cannot tell. \
Before building anything, we expected the largest lift to be the closest to the marker, and it came out at 6–10 instead. Close to the marker, the outside classifier is already very good (0.905), which may leave the probe little room.

Against the stronger classifier, the lead disappears. At 6–10 tokens, the probe and the 7B classifier are level. So the lead we measured says more about the classifier we built than about anything hidden in the model. \
For this model, this marker and this distance, the text keeps up with the internals. \
But two limits apply. We ran this test in one band only. And the stronger classifier is not a reader of the text. It is a probe on the states of a second model that was given the text. So it shows that the information is in the text. It does not show that a monitor reading the text would find it.

Both results above are about how well the marker can be forecast, and we chose the marker because it looks like a visible sign of reconsideration. Our next step, the hand audit, shows that only 13 of 100 markers are judged reconsiderations by our definition. The others are followed by no visible change. So counting markers is a weak measure of reconsideration in this model. This matters beyond our experiment, because studies of reflection in reasoning models often start from keywords of this kind [[3]](#ref-3) [[8]](#ref-8).

The exploratory analyses help locate the gap. Against the text alone, the probe's lift at 6–10 tokens is +0.147, about three times its lift over the full outside classifier. The output state alone scores as well as the full outside classifier. On a different task, Yuan et al. measure a gap of 0.197 between a probe and a classifier on the surface text [[4]](#ref-4). Our numbers suggest that part of such a gap can come from the opponent being weak. A larger model given only the text matches the probe, and once our own classifier is given the output state, most of the gap is gone. \
This is also compatible with the second explanation of Wu et al. [[5]](#ref-5): what the model computes for the current token already carries what comes next. A follow-up experiment is needed to test this.

Future work. A probe shows what can be read, not what the model uses. Steering the model along the probe's direction would test whether that direction causes the marker. \
The audit shapes how such a test should be scored: since few markers are reconsiderations, counting markers would not be enough. The outcome should be whether the reasoning changes, or whether the answer is right. \
While labelling, we saw that most markers were re-checks that changed nothing, which raises a question: does that re-checking help the model reach the right answer? \
A smaller step is to run the stronger classifier on the three other bands, as an exploratory analysis.

## 7. Limitations

- One model, one dataset, and a label that is mostly one word. The results say nothing about other models, tasks or markers.
- The probe, the outside classifier and the 7B classifier each chose the smallest regularization value in the grid in some bands, and the outside classifier scored slightly below its own output-state input in the two near bands. The grid may have been too narrow, so the scores on both sides could be slightly off.
- The 7B classifier comes from the same family and teacher as the 1.5B. The two may share more than the text, which weakens the evidence that the information is in the text.
- The stronger classifier was run for band 6–10 only, as registered. The smaller lead at 2–5 tokens was not tested against it.
- The audit has one annotator, knowing which band was positive. Another annotator could count differently.
- The audit's definition counts only a visible change within two paragraphs. A wider definition would count more markers as reconsiderations.
- Lexicon recall was not measured. The audit covers the markers the lexicon found, not the reconsiderations it missed.

## Reproducibility

Code, traces, labels, the audit sheet, the frozen probes and all result files are in [the repository](https://github.com/alatruwe/before-the-wait). Model weights are downloaded at a pinned revision. The activations, the example set and the outside classifiers are too large to commit: the scripts rebuild them, and their hashes are recorded so a rebuild can be checked.

To reproduce the run:

- **Models:** the 1.5B at revision `ad9f0ae0`, the 7B at revision `916b56a4`, both run in half precision (fp16) on an Apple M4 Pro.
- **Prompt:** no system prompt. The user turn is the problem, followed by: `Please reason step by step, and put your final answer within \boxed{}.`
- **Seeds:** 20261018 for the draw of the 320 problems, 20261019 for the split and the bootstrap, 20261020 for the draw of the audit sample, 20261021 for the per-trace plots.
- **Lexicon:** copied from FrictionMap at commit `6bc1552d`.
- **Package versions:** listed in [`notes/environment.md`](https://github.com/alatruwe/before-the-wait/blob/main/notes/environment.md).

**A note on wording.** This report and the repository's files do not use the same names. The pre-registration, the decisions log and the result files call the outside classifier the *rival* or the *outside reader*, and the stronger classifier the *stronger rival* or the *7B reader*. They name the same things. The probe is called the probe in both. The audit files label a marker real when it is a reconsideration and false when it is not.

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

Each was recommended in a planning session, decided by the author, and dated before the data it concerns existed. Full text and reasons are in [methodology/decisions.md](https://github.com/alatruwe/before-the-wait/blob/main/methodology/decisions.md).

| ID | Date | What it fixed |
| --- | --- | --- |
| D15 | 2026-11-13 | Where post-freeze data contact is recorded |
| D16 | 2026-11-13 | The per-band flag for too few onsets after generation |
| D17 | 2026-11-13 | No top-up of traces if a band is short |
| D18 | 2026-11-14 | Dropping unmatched positives if negatives of a kind run out (never triggered) |
| D19 | 2026-11-14 | The outside classifier's entropy uses the raw output distribution |
| D20 | 2026-11-14 | The outside classifier's look-back windows count the prompt |
| D21 | 2026-11-14 | The outside classifier's implementation details, each chosen not to handicap it |
| D22 | 2026-11-15 | The verdict procedure: interval method, seeds, resampling unit |
| D23 | 2026-11-15, final 2026-11-19 | The audit procedure |
| D24 | 2026-11-21 | The stronger classifier: layers, verdict rule, second test scoring |
| D25 | 2026-11-21 | How each exploratory analysis is computed |

D25 was decided after the confirmatory verdicts, the audit and the stronger-classifier result were known. That is the order the pre-registration sets for exploratory work.
