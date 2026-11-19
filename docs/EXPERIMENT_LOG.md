# Experiment Log

One entry per experiment, in the order they were run. Every number is copied from a file the run
wrote; the file is named. Entries are not edited afterwards: a later run gets a new entry.

Conventions
- Metric: macro-F1 over the 8 SortWaste classes unless stated otherwise. "Per crop": every crop
  counts. "Per object": the class probabilities of the up to four crops of an object are averaged first.
- Intervals are 95% bootstrap intervals from resampling whole objects (2,000 resamples).
- Splits: train 15,225 crops of 3,824 objects, val 3,384 of 854, test 3,314 of 839
  (`reports/prepare/PREPARE_REPORT.md`). No object is shared between train and val or test;
  13 objects are shared between val and test (dataset card 4.3).
- Model selection always uses the validation split. Where a test score was seen before a later
  decision, the entry says so.

---

## F-01: first baseline, one fixed setting (2026-11-13)

**Question.** How well can the from-scratch MLP classify crops from 64 SVD features?
**Setup.** `tools/run_fundamentals.py`, NumPy only. Crops block-averaged to 32x32, PCA to 64
whitened components (fitted on train). Softmax regression (64-8) and MLP 64-128-64-8, ReLU, He
initialisation, momentum 0.9, learning rate 0.05, batch 64, weight decay 0.0001, 60 epochs, the
epoch with the best validation macro-F1 kept. Class weighting none / balanced, chosen on validation.
**Records.** `experiments/fundamentals_history/F-01/` (5 run folders).

| model | chosen | epoch kept | val | test | train macro-F1 after epoch 60 |
|---|---|---|---|---|---|
| softmax regression | weighting none | 3 | 0.205 | 0.181 | 0.188 |
| MLP | weighting none | 4 | 0.231 | 0.223 | 0.775 |

Five seeds of the MLP setting: test 0.213 on average (standard deviation 0.009).

**Reading.** The code learns (training macro-F1 reaches 0.78) but the MLP memorises: validation
peaks at epoch 4 and the validation loss then climbs from about 1.5 to 5.3. `metal` and `pet_oleo`
are never recognised (F1 0). A baseline stopped at epoch 4 with an aggressive learning rate is not
a fair reference for the later CNNs.
**Decision.** Tune learning rate and weight decay on validation (F-02).
**Note.** The test scores above were seen before F-02 was defined.

## F-02: first grid (2026-11-13)

**Setup.** As F-01, but for each model every combination of learning rate 0.005 / 0.02 / 0.05,
weight decay 0.0001 / 0.001 / 0.01 and weighting none / balanced: 18 runs per model.
**Records.** `experiments/fundamentals_history/F-02/` holds the 20 runs that are not part of F-03;
the other 16 settings were run again, with identical results, in F-03.

| model | chosen | epoch kept | val | test |
|---|---|---|---|---|
| softmax regression | balanced, lr 0.005, weight decay 0.0001 | 49 | 0.233 | 0.209 |
| MLP | balanced, lr 0.005, weight decay 0.01 | 36 | 0.278 | 0.252 |

**Reading.** Validation improved from 0.231 to 0.278 for the MLP. Both winners sit in a corner of
the grid (smallest learning rate; for the MLP also the largest weight decay), so a better setting
could lie outside it.
**Decision.** Move the grid once towards smaller steps and stronger decay (F-03), then stop.
**Note.** The decision was made from the validation table; the two test scores had been seen.

## F-03: final baseline grid (2026-11-13)

**Setup.** Learning rate 0.002 / 0.005 / 0.02, weight decay 0.001 / 0.01 / 0.03 / 0.1, weighting
none / balanced: 24 runs per model. This is `configs/fundamentals.yaml` as it stands.
**Records.** `reports/fundamentals/FUNDAMENTALS_REPORT.md` section 5, `results.json`,
`experiments/fundamentals/` (48 grid runs + 1 SGD run), weights in `models/fundamentals/`.
Stage run time: 373 s.

| model | chosen | epoch kept | val, per crop | **test, per crop** | test accuracy | test, per object |
|---|---|---|---|---|---|---|
| majority class (`pead`) | | | 0.069 | 0.051 (0.047 to 0.056) | 0.258 | 0.051 |
| softmax regression, 520 parameters | balanced, lr 0.002, weight decay 0.1 | 49 | 0.234 (0.211 to 0.257) | 0.215 (0.194 to 0.235) | 0.300 | 0.225 (0.199 to 0.252) |
| **MLP 64-128-64-8**, 17,096 parameters | balanced, lr 0.005, weight decay 0.01 | 36 | 0.278 (0.250 to 0.306) | **0.252 (0.231 to 0.273)** | 0.358 | 0.247 (0.224 to 0.271) |

Five seeds of the chosen MLP setting: test 0.252 on average, standard deviation 0.007, range 0.246 to 0.264.

**Reading.**
- The MLP setting chosen in F-02 is confirmed, now as an interior point of the grid: weight decay
  0.03 underfits (0.221) and 0.1 stops the network learning altogether (training macro-F1 0.03).
- Softmax regression is insensitive: with balanced weighting and the two smaller learning rates it
  scores 0.228 to 0.234 whatever the weight decay. Its winner is again a corner, but by 0.001, far
  inside the noise.
- The hidden layers are worth about 0.04 macro-F1 on test (0.252 against 0.215); the intervals of
  the two models overlap slightly, the five-seed spread of the MLP (0.246 to 0.264) lies above the
  softmax score.
- Rare classes stay poor: F1 0.075 for `metal`, 0.092 for `cardboard`, 0.072 for `pet_oleo`, with
  64, 53 and 36 test crops. Balanced weighting makes the model predict them (recall 0.13, 0.30,
  0.08) at very low precision (about 0.05 to 0.06).
- Overfitting remains at the chosen setting: training macro-F1 0.52 against 0.26 on validation
  after 60 epochs (weight decay 0.001: 0.87 against 0.23).
- Momentum against plain SGD, everything else equal: training loss after 60 epochs 1.25 against
  1.57; SGD never reaches the loss momentum has after 10 epochs (1.49); best validation 0.278
  against 0.248.

**Conclusion.** The baseline for every later classifier is **test macro-F1 0.252 per crop**
(0.247 per object). The design's provisional target "at least 0.15 above the MLP baseline" becomes
0.40. The limit is the input, not the classifier: 64 linear features of a 32x32 crop keep 84% of
the pixel variance but little of what separates one plastic from another.

**Limits.** One feature recipe (32x32, 64 components) was used and not tuned. The validation
figures are optimistic by construction (24 settings per model, 60 epochs each, were compared on it); the
test figures were not used for any choice, but F-01 and F-02 test scores were seen while the grid
was being revised.

---

# Week 3: learning rules and training studies

All of week 3 is one run of `train.bat learning` (2026-11-13, 60 s, seed 20261112): report
`reports/learning/LEARNING_REPORT.md`, numbers `reports/learning/results.json`, per-run curves
`experiments/learning/`. **The test split is not read by this stage**; "validation" below is the
validation split. `tests/test_learning_artifacts.py` asserts every conclusion written here against
the numbers of the run.

## L-01: four optimizers on a two-dimensional ravine

**Setup.** f(w) = 1/2 (w1^2 + 50 w2^2), start (-4, 1.5), learning rate 0.025, momentum 0.9, 100
steps; SGD imitated by gradient noise of standard deviation 1.

| optimizer | f after 10 steps | after 100 steps | first step below 0.01 |
|---|---|---|---|
| gradient descent | 4.82 | 0.051 | never |
| SGD | 4.77 | 0.040 | never |
| momentum | 26.7 | 0.0022 | 70 |
| Nesterov | 0.85 | 0.0000066 | 31 |

**Reading.** Gradient descent kills the steep direction in a few steps and then crawls along the
valley floor. Momentum travels faster but swings across the valley (worse than GD after 10 steps,
23 times better after 100). Nesterov damps the swinging and is first by a wide margin.
**A first setting failed and was replaced.** With curvature 25 and learning rate 0.07, Nesterov
diverged (f = 3e42 after 80 steps) while the others converged. That is correct behaviour, not a
bug: on a quadratic, Nesterov is stable only for lr x curvature < 2(1 + mu)/(1 + 2 mu) = 1.36,
momentum for < 3.8, gradient descent for < 2; the setting had 1.75. The limits are now a function
(`stability_limit`) with a unit test, and the comparison uses a learning rate inside all three.

## L-02: four optimizers on the baseline task

**Setup.** The F-03 baseline MLP and its setting (weight decay 0.01, balanced loss), learning rate
0.005, same initial weights, 30 epochs. GD uses the whole training set per step (1 step per epoch);
the others 238 minibatch steps per epoch in the same order.

| optimizer | training loss after epoch 1 | after epoch 30 | best validation macro-F1 |
|---|---|---|---|
| gradient descent | 2.938 | 2.541 | 0.101 |
| SGD | 2.155 | 1.709 | 0.228 |
| momentum | 1.904 | 1.361 | 0.260 |
| Nesterov | 1.909 | 1.344 | 0.267 |

**Reading.** Per pass over the data, one exact step is far less useful than 238 noisy ones.
Momentum is clearly ahead of plain SGD; Nesterov and momentum are indistinguishable here (their
difference, 0.007, is the size of the seed-to-seed standard deviation measured in F-03, and this
study used one seed). All four cost about the same time (3 to 5 s for 30 epochs).

## L-03: activation functions

**Setup.** MLP 64-64-64-64-64-64-8 (five hidden layers), Xavier initialization, momentum, learning
rate 0.005, 15 epochs, no weight decay; only the activation changes. Gradients measured on 512
training crops before training.

| activation | weight gradient, layer 1 / last hidden layer | training loss after 15 epochs | best validation macro-F1 |
|---|---|---|---|
| step | 0 / 0 | 1.741 | 0.120 |
| sigmoid | 5.5e-06 / 7.8e-03 (ratio 0.0007) | 1.750 | 0.069 |
| tanh | 2.7e-03 / 3.3e-03 (ratio 0.81) | 1.153 | 0.221 |
| ReLU | 1.3e-03 / 3.0e-03 (ratio 0.44) | 1.078 | 0.223 |

**Reading.** The step function passes no gradient at all: only the output layer learns, on random
binary features. With sigmoid units the gradient shrinks about 1,400 times between the last and the
first hidden layer, and the network does not leave the loss of "always predict the class
frequencies" (1.75) in 15 epochs. tanh and ReLU keep the gradient within a factor of about 2 across
the five layers and train. This is the vanishing-gradient problem, measured.

## L-04: weight initialization

**Setup.** As L-03 with ReLU; only the initializer changes.

| initializer | spread of the last hidden layer's outputs before training | training loss after 15 epochs | best validation macro-F1 |
|---|---|---|---|
| zeros | 0 | 1.748 | 0.069 |
| normal, standard deviation 0.01 | 4.6e-07 | 1.748 | 0.069 |
| Xavier | 0.156 | 1.078 | 0.223 |
| He | 0.798 | 1.032 | 0.221 |

**Reading.** With zero weights nothing reaches the output and no gradient comes back; only the
output biases move. Small random weights shrink the signal about 18 times per layer (0.046 after
the first layer, 4.6e-07 after the fifth), so it is gone and the result is the same as zeros. Xavier
loses a quarter to a third of the spread per ReLU layer (0.56 to 0.16); He, designed for ReLU, keeps
it (0.81 to 0.80). Both train; He reaches a lower training loss, with no difference on validation.

## L-05: Hebb's rule and Oja's rule

**Setup.** One linear neuron, 3,072 inputs (centred 32x32 training crops), 20,000 single-sample
updates, learning rate 0.0001, same random start. Reference: first right-singular vector from F-03's SVD.

| rule | length of w at the end | \|cos\| to the SVD direction (start 0.002) |
|---|---|---|
| Hebb | 1.4e+29 | 0.996 |
| Oja | 1.003 | 0.996 |

**Reading.** Both rules find the direction of largest variance without any target (|cos| 0.99
after 2,900 updates). Hebb's weights grow exponentially; Oja's decay term holds the length at 1.
The variance of Oja's output, 38.32, matches the largest eigenvalue from the SVD, 38.56: a neuron
with a local learning rule has computed the first principal component.

## L-06: competitive learning

**Setup.** 8 winner-take-all units on six colour features of the crop centre (mean and standard
deviation of R, G, B), 10 epochs, no labels.
**Result.** Quantization error 2.83 to 1.35; every unit wins between 1,118 and 2,469 crops (no dead
unit). Against the class labels: purity 0.343 on training (0.269 if everything were one cluster),
0.430 on validation (0.381); normalised mutual information 0.056 and 0.078 (0.001 and 0.004 with
shuffled labels).
**Reading.** The rule does its job: it finds compact colour clusters. But colour says little about
material: the clusters are related to the classes clearly above chance and far below useful. This
agrees with F-03, where pixel-level features gave macro-F1 0.25.

## L-07: perceptron and delta rule

**Setup.** Gates AND and XOR; then `pet` against `pead` on the 64 SVD features (6,996 training and
1,809 validation crops), 30 epochs.
**Result.** AND: converged in 4 epochs. XOR: no epoch without a mistake in 25.

| rule | validation accuracy | behaviour |
|---|---|---|
| always the larger class | 0.713 | |
| perceptron | 0.701 at the end, between 0.578 and 0.719 over the epochs | 2,531 corrections in the first epoch, 2,496 in the last: no progress |
| delta rule | 0.777 | squared error 0.1928 to 0.1847; the exact least-squares minimum is 0.1832 |
| least squares, exact | 0.779 | |

**Reading.** The perceptron's guarantee holds only for separable data. On real crops it never
settles, its accuracy depends on the epoch it is stopped at, and it ends below the trivial answer.
The delta rule minimises a smooth error instead of counting mistakes and converges to within 1% of
the exact least-squares solution.

## L-08: restricted Boltzmann machine

**Setup.** 256 binary visible units (16x16 crops thresholded at their own mean), 64 hidden units,
contrastive divergence with one Gibbs step, learning rate 0.05, 20 epochs (5.5 s).

| | before | after |
|---|---|---|
| wrong pixels in the reconstruction, validation | 33.2% | 10.9% (training 10.0%) |
| mean free energy, validation crops | -86.9 | -285.8 (training -291.3) |
| mean free energy, scrambled patterns | -86.9 | -159.4 |

**Reading.** Without any target, the model learns to give real crop patterns a much lower energy
(higher probability) than patterns with the same pixel statistics but no spatial structure: the gap
grows from 0 to 126. Reconstruction error falls to a third of the "most frequent value per pixel"
answer (33.2%). Training crops sit 5.5 below validation crops in free energy, a small sign of
overfitting.

## L-09: Hopfield associative memory

**Setup.** 256 units, Hebbian one-shot storage, recall from cues with 10% of units flipped.
**Result.** Random patterns: every cue recalled without error up to 16 stored patterns, 95% at 20,
35% at 36, none at 48; mean overlap still 0.95 at 36 and 0.68 at 48. Crop patterns: every cue
recalled up to 4 stored patterns, 17% at 6, 0% at 8.
**Reading.** Random patterns behave as theory says (error-free recall up to about N/(4 ln N) = 11.5,
recall with few errors up to 0.138 N = 35). Real crop patterns fail about four times earlier,
because they resemble each other (mean absolute overlap 0.204 against 0.049 for random patterns)
and Hebbian storage has no way to separate similar memories. In the example recall the energy falls
from -106.8 to -164.2.

## L-10: function approximation

**Setup.** sin(2 pi x) + 0.3 x on [-1, 1], 200 points with noise 0.1; MLP 1-32-32-1, tanh, 3,000 epochs.
**Result.** Root-mean-square error against the true function: 0.042 (straight line: 0.660); training
loss 0.0055 against a noise floor of 0.0050.
**Note.** With 600 epochs the same network was still underfitting (error 0.13, above the noise
level); the run length was raised to 3,000. No held-out data is involved in this toy problem; the
error is measured against the known function.

---

## T-01: stream monitor, LSTM against tanh RNN and two baselines (2026-11-14)

**Question.** Can a recurrent network forecast the composition of the next 2 s of the belt better
than assuming it stays as it is?
**Setup.** `tools/run_lstm.py`, `configs/lstm.yaml`, CPU. Windows of 30 frames (6 s) inside the
SortWaste scenes, target the class composition of the next 10 frames (2 s); 24 features per frame
from the annotations (objects per class, new objects per class, class shares). Stacked LSTM 2 x 64
(56,905 parameters) and tanh RNN 1 x 64 (6,345), Adam 0.001, three seeds each; the epoch with the
lowest validation composition error is kept. Target stream `plastic`, alert above 35% contaminants.
Windows: train 2,828 (19 scenes), val 624 (4), test 620 (4).
**Records.** `reports/lstm/results.json`, `experiments/lstm/*.csv`.

| model | val composition error | val purity error | test composition error | test purity error | test alert F1 |
|---|---|---|---|---|---|
| stacked LSTM (seed chosen on val) | 4.02 | 5.81 | 4.05 (+-0.06 over seeds) | 6.37 (+-0.12) | 0.53 |
| tanh RNN (seed chosen on val) | 3.65 | 5.18 | 3.77 (+-0.06) | 5.74 (+-0.10) | 0.56 |
| persistence | 4.96 | 8.25 | 4.73 | 7.29 | 0.31 |
| moving average | 5.54 | 8.13 | 5.20 | 7.74 | 0.02 |

Errors in percentage points (mean absolute).

**Reading.** Both learned models beat both baselines on every measure, on validation and test. The
smaller tanh RNN beats the LSTM by 0.6 points of purity error, more than five seed standard
deviations; this was already visible on validation. Every run keeps epoch 7 or 8 of 22 to 23:
afterwards the validation loss rises (LSTM 1.90 to 2.23) while the training loss keeps falling
(1.80 to 1.66). With 19 short training scenes, the larger model overfits sooner; a 30-frame window
of a slowly changing mixture does not need the LSTM's long memory.
**Decision.** The application keeps the stacked LSTM, although validation prefers the RNN: the
compendium asks for a *deep* RNN or LSTM as the sequential component (CT7a), and the one-layer RNN
is not deep. The cost is 0.6 points of purity error, small next to the 8-point purity target. Open
for the student to overrule (the choice is one line in `tools/run_lstm.py`). Running the forecaster
on detector features is evaluated by the stage `evaluate` (week 7).
**Confirmed** by the student on 2026-11-14: the application keeps the LSTM.

---

## C-01: classification benchmark, four CNNs against the week-2 baseline (2026-11-14)

**Question.** How much better than the from-scratch MLP (test macro-F1 0.252) do CNNs classify the
SortWaste crops, and does ImageNet pre-training help?
**Setup.** `tools/run_classify.py`, `configs/classify.yaml`, GPU (RTX 3050 4 GB), float16 autocast.
SGD with Nesterov momentum 0.9, batch 128, 2 warm-up epochs then cosine to zero, label smoothing
0.1, loss weighted balanced by class, GPU augmentation on training crops only. WasteCNN at 64 px,
40 epochs; ResNet-18 and GoogLeNet at 128 px, 30 epochs, ImageNet weights, learning rate 0.003 /
0.01 / 0.03 chosen on validation; ResNet-18 from random weights (lr 0.05) as the transfer-learning
control. The epoch with the best validation macro-F1 is kept. 21 runs, 125 minutes of training.
**Records.** `reports/classify/CLASSIFY_REPORT.md`, `reports/classify/results.json`,
`experiments/classify/<run>/metrics.csv`, weights in `models/classify/`.

| model | run chosen on validation | parameters | val | test per crop | test per object |
|---|---|---|---|---|---|
| WasteCNN (scratch) | wastecnn_no_class_weighting | 1,175,272 | 0.576 | 0.569 (0.508 to 0.615) | 0.596 |
| ResNet-18 (scratch) | resnet18_scratch | 11,180,616 | 0.487 | 0.477 (0.436 to 0.511) | 0.491 |
| ResNet-18 (ImageNet) | resnet18_imagenet_lr0.01 | 11,180,616 | 0.611 | 0.614 (0.570 to 0.651) | 0.650 |
| GoogLeNet (ImageNet) | googlenet_imagenet_lr0.03 | 5,608,104 | 0.648 | 0.655 (0.606 to 0.694) | 0.698 |
| baseline MLP (week 2) | | 17,096 | | 0.252 (0.231 to 0.273) | 0.242 |

Paired bootstrap differences on test (whole objects resampled): GoogLeNet minus baseline +0.404
(+0.358 to +0.442); ResNet-18 minus GoogLeNet -0.041 (-0.072 to -0.010); ResNet-18 ImageNet minus
ResNet-18 scratch +0.137 (+0.103 to +0.169).

**Reading.** Every CNN beats the baseline by a wide margin, and all four meet the 0.40 target.
Pre-training is worth 0.137 macro-F1 on ResNet-18. With random weights, the 11-million-parameter
ResNet-18 is worse than the 1.2-million-parameter WasteCNN: 15,225 crops are too few to train a
large network from nothing. GoogLeNet beats ResNet-18 with half the parameters; the interval of the
difference just excludes zero. Both fine-tuned networks overfit strongly (training macro-F1 0.86
and 0.92 at the kept epoch, against 0.61 and 0.65 on validation), but validation keeps rising slowly
to the end, so the kept epoch is late (30 and 27 of 30). The weakest class is `cardboard` (F1
0.345; 32% of its test crops are called `pead`); `pet` and `ecal` are best (0.86, 0.83).
**Decision.** GoogLeNet (ImageNet, lr 0.03) is the selected classifier (`models/classify/selected.json`).
**Notes.** (1) The test split was read once, after the selection had been written; a test in
`tests/test_classify_artifacts.py` checks that order in the source. (2) The evaluation ran three
times on the same weights (the report text was corrected twice); validation and test values
differed in the third decimal (ResNet-18 validation 0.610, 0.611, 0.611), because float16 inference
on the GPU is not bit-for-bit repeatable. The numbers above are from the last pass. (3) The stage
took 145 minutes (125 of them training; estimate 120). Two runs overlapped a detector check that was
started on the same GPU and were slowed (resnet18_imagenet_lr0.03: 12.9 minutes against 7.5 for
lr 0.01). Since then only one GPU job runs at a time.

## C-02: one-factor experiments on WasteCNN (2026-11-14)

**Question.** Which training settings matter for a small CNN trained from scratch on these crops?
**Setup.** As C-01. The reference (batch norm, dropout 0.3, weight decay 0.0005, full augmentation,
lr 0.05, He initialisation, balanced class weighting) is trained with three seeds, and eleven runs
each change one setting. A change counts only if it moves validation macro-F1 by more than the
spread of the three reference seeds (0.496, 0.491, 0.477: spread 0.018).
**Records.** `reports/classify/CLASSIFY_REPORT.md` section 5, `ablations.png`, `overfitting_curves.png`.

| change | val macro-F1 | vs reference | beyond the seed spread | train - val at the last epoch |
|---|---|---|---|---|
| reference | 0.496 | | | +0.039 |
| batch norm off | 0.316 | -0.180 | yes | -0.002 |
| dropout 0 | 0.488 | -0.008 | no | +0.077 |
| dropout 0.5 | 0.481 | -0.015 | no | +0.028 |
| weight decay 0 | 0.464 | -0.032 | yes | +0.039 |
| weight decay 0.005 | 0.448 | -0.047 | yes | +0.025 |
| no augmentation | 0.463 | -0.033 | yes | +0.573 |
| geometric augmentation only | 0.498 | +0.002 | no | +0.070 |
| lr 0.01 | 0.444 | -0.051 | yes | +0.022 |
| lr 0.2 | 0.476 | -0.020 | yes (barely) | +0.033 |
| Xavier initialisation | 0.482 | -0.014 | no | +0.038 |
| no class weighting | 0.576 | +0.080 | yes | +0.134 |

**Reading.** Batch normalisation is the largest single factor: without it the network trains
slowly and ends 0.18 lower, with no train-validation gap at all (it underfits). Without
augmentation the network memorises the training crops (training macro-F1 1.000; validation peaks
at epoch 20, and its loss then rises by 0.20): the clearest overfitting case of the study. Colour
augmentation adds nothing measurable on top of the geometric part. Dropout and the initialisation
scheme make no measurable difference; with batch norm in the network, He against Xavier hardly
matters. Both the learning rate and the weight decay have their optimum inside the tested range.
The surprise is class weighting: training **without** it is 0.080 better on validation macro-F1,
although macro-F1 weights every class equally. Balanced weighting gives a `pet_oleo` crop (192 in
training) about 21 times the weight of a `pead` crop (4,095). That inflates rare-class recall at the
cost of precision (GoogLeNet, trained with weighting: `pet_oleo` recall 0.917, precision 0.446) and
makes the gradient noisy. In week 2 the NumPy MLP preferred balanced weighting on validation (F-03);
WasteCNN does not.
**Decision.** The WasteCNN entry of the benchmark is the best WasteCNN run on validation, which is
this one. ResNet-18 and GoogLeNet were trained only with balanced weighting, so their scores may be
too low; the report says so in section 8. Retraining the two selected settings without weighting
would take about 17 minutes of GPU time (both learning-rate grids: about 55). It is a candidate for
week 8, subject to approval. (Not done: on 2026-11-15 the student decided to keep the weighting; C-04.)

## C-03: ImageNet weights, feature maps and 3D convolution (2026-11-14)

**ImageNet check.** Every tensor of the released files was copied into the networks defined here
(ResNet-18: 102 tensors, 11,689,512 values; GoogLeNet: 344 tensors, 6,624,904 values, the two
auxiliary heads left out). On 8 validation crops, each network with ImageNet weights gives 5
different top-1 labels, mostly plausible near misses ("plastic bag" for film and rigid plastics).
The top-1 label of one network is in the top 5 of the other for 81% of the crops; with random
weights for 0%. A first version of the check looked only at confidence and was wrong: GoogLeNet
with random weights is also confident (seeded run: mean top probability 1.000), but gives all 8
crops the same answer. The random networks are now seeded, so the check repeats exactly.
**Fine-tuning.** ResNet-18's first stage moved 12.0% of its weight norm, the last stage 15.1%
(`weight_change.png`): the early, generic filters change least, `conv1` least of all (6.6%).
**3D convolution.** Four hand-set 3x3x3 kernels over 8 consecutive frames of a validation scene
match a loop implementation to 2.2e-16, and the kernel that only sees the middle frame equals a 2D
convolution exactly. On this footage edges single out the objects better than motion does
(response on objects against elsewhere: spatial edge 3.81, temporal difference 2.33), because
everything on the belt moves together.
**Problem met.** The crops-per-second figure in `results.json` first included cuDNN's algorithm
search, which runs once per new batch shape; the same ResNet-18 architecture then measured 848 and
4,611 crops/s. The timing now follows an untimed pass: WasteCNN about 6,100 crops/s, ResNet-18
3,800 to 4,600, GoogLeNet 3,100 (batch 256, resizing on the GPU included).

## D-00: learning checks of the two detectors before the long runs (2026-11-14)

These are not results: scratchpad scripts on subsets, run to decide whether the overnight run may start.
- **WasteYOLO-R18**, 256 training frames, 12 epochs (192 steps), augmentation on: loss 210 to 76;
  validation mAP50 0.29, mAP50-95 0.18 at epoch 12; 46 to 50 frames/s; peak GPU memory 2.3 GB.
- **RetinaNet-R18**, same setting (384 steps): loss 1.79 to 1.09, validation mAP50 0.019. The
  classification loss stays at its starting value (1.13) for about 120 steps before it falls, as
  expected with a focal loss and a 0.01 prior. To rule out a bug, it was trained on 32 frames
  without augmentation and evaluated on the same frames (400 steps): loss 1.79 to 0.75, with mAP50
  rising alongside (0.003, 0.025, 0.069, 0.082). A mismatch between box encoding and decoding, or a
  wrong assignment, would not give falling box loss and rising mAP together.

**Decision.** Start the full runs with the designed settings: WasteYOLO 100 epochs (about 22,000
steps), RetinaNet 60 epochs (about 27,000 steps). Risk recorded: RetinaNet may still be short of
convergence after 60 epochs; its learning curve will show whether it is.

## C-04: what class weighting does per class (2026-11-14)

**Question.** C-02 found that WasteCNN without class weighting has the higher validation macro-F1.
Where does the gain come from?
**Setup.** The stored weights of `wastecnn_reference` (balanced weighting) and
`wastecnn_no_class_weighting`, evaluated on the validation crops on the CPU in float32 (scratchpad
script; it reproduces the recorded macro-F1 of both runs exactly: 0.496 and 0.576). Validation only.

| class | precision, weighted | precision, unweighted | recall, weighted | recall, unweighted |
|---|---|---|---|---|
| pet | 0.710 | 0.665 | 0.869 | 0.908 |
| pead | 0.889 | 0.810 | 0.490 | 0.756 |
| mixed_plastic_soft | 0.454 | 0.448 | 0.282 | 0.368 |
| ecal | 0.688 | 0.699 | 0.741 | 0.811 |
| metal | 0.202 | 0.857 | **0.737** | **0.316** |
| cardboard | 0.125 | 0.450 | **0.409** | **0.164** |
| mixed_plastic_rigid | 0.442 | 0.529 | 0.509 | 0.481 |
| pet_oleo | 0.356 | 0.700 | 0.900 | 0.700 |

**Reading.** Weighting buys recall on the rare classes with many false alarms: with it, four of five
crops called `metal` are something else. Without it, the rare classes are called rarely but
correctly, and the frequent classes gain recall. Macro-F1 prefers the second trade. For quality
control the first may matter more: `metal` and `cardboard` are contaminants of the plastic stream,
and without weighting the classifier finds only a third of the metal and a sixth of the cardboard.
**Decision.** No change to the benchmark (it is selected on macro-F1, as designed). The open point
"retrain the fine-tuned networks without weighting" now carries this trade-off: it would likely
raise macro-F1 and lower the recall of the rare contaminants. Which matters more is a requirement
question for the student, not a tuning question.
**Decision of 2026-11-15 (student).** Keep the balanced weighting; the fine-tuned networks are not
retrained without it. Catching the contaminants is the purpose of the controller, so their recall
counts for more here than macro-F1. The benchmark stays selected on macro-F1 (its WasteCNN entry is
still `wastecnn_no_class_weighting`), and section 8 of `reports/classify/` states the trade-off as a
design decision (sentence added to `tools/run_classify.py`; the report was rebuilt from the saved
`results.json`, nothing retrained).

## D-01: detection benchmark, WasteYOLO-R18 against RetinaNet-R18 (2026-11-14)

**Question.** Which detector to keep for the application, and does it reach the provisional targets
(test mAP@0.5 0.45, count-purity error 8 points per 5 s window)?
**Setup.** `train.bat detect`, full SortWaste training split (3,590 frames), ImageNet backbones,
designs as in `configs/detect.yaml`. Epoch kept per run: best validation mAP@0.5:0.95 (EMA weights).
Detector chosen on validation mAP@0.5:0.95; test frames evaluated once. Report: `reports/detect/`.

| model | epochs run | epoch kept | val mAP@0.5 | test mAP@0.5 | test mAP@0.5:0.95 | test purity error | train min |
|---|---|---|---|---|---|---|---|
| WasteYOLO-R18 | 55 of 100 (early stop) | 30 | 0.454 | 0.455 | 0.332 | 5.0 points | 78 |
| RetinaNet-R18 | 60 of 60 | 60 | 0.419 | 0.438 | 0.284 | 5.7 points | 167 |

**Reading.**
- Both targets met by the selected WasteYOLO-R18, the mAP target only just (0.455 against 0.45).
  The two detectors are close at IoU 0.5; WasteYOLO's boxes are tighter (test mAP@0.75 0.383
  against 0.310). Published results on this test set with larger models (Faster R-CNN,
  RetinaNet, YOLOv11) are 0.57 to 0.59 mAP@0.5 (`docs/DESIGN.md` section 8): the 4 GB laptop
  models here are clearly below them.
- RetinaNet converged: validation mAP@0.5 stayed at 0.418 to 0.420 from epoch 40 to 60, so the risk
  noted in D-00 did not happen.
- WasteYOLO stopped early at epoch 55 (patience 25 epochs after its best epoch, 30). Its learning
  rate was then still 0.0045, almost half the start value: the cosine schedule was laid out over
  100 epochs and never reached its low end. A run that anneals within its epochs might do better;
  this is a candidate rerun (about 1.5 to 2.5 GPU hours), not a result.
- The rare classes are the weak point, and they are the contaminants that quality control needs:
  test AP@0.5 for `cardboard` 0.038 (14 objects) and `metal` 0.197 (16 objects). The image
  classifier (C-04) shows the same pattern.
- WasteYOLO under-counts at its quality-control threshold (0.7, chosen on validation): bias -3.2
  points, 6.5 objects per frame off. It raised 10 alerts where 4 were due (all 4 found).
- At one frame per call, WasteYOLO runs faster in float32 (13.6 ms with decoding) than in float16
  (18.3 ms); RetinaNet is faster in float16 (21.1 against 29.3 ms). A likely cause, not measured:
  with one small frame at a time, autocast's casting overhead outweighs the cheaper arithmetic for
  the smaller network.
**Decision.** Keep WasteYOLO-R18 for the application. Report rare-class AP as fragile, not as a
model property. Open: rerun WasteYOLO with the schedule fitted to the stop (needs approval).

## S-00: segmentation ran out of GPU memory on its first batch (2026-11-14)

**Problem met.** The full `segment` run stopped on its first training step: `CUDA out of memory.
Tried to allocate 1.60 GiB` in the instance-mask loss. The loss copied the image's 32 prototype
maps once for every positive point (`proto[bi]`, positives x 32 x 96 x 160 floats); the first batch
had 760 positives. The smoke run (64 frames) had too few positives per batch to show it.
**Fix.** `wsc/train/detection_losses.py`: the mask loss is computed one image at a time as a
matrix product with that image's prototypes, and each image's part is checkpointed, so its
per-pixel tensors are recomputed in the backward pass instead of kept. The loss is unchanged: a new
unit test (`tests/test_segmentation.py`) checks value and gradients against the old formula
(float64, equal to 1e-10).
**Check before restarting.** One training step on the heaviest real batches (scratchpad script,
same model, loss, AMP and memory budget): the first batch of epoch 1 (760 positives) and the 16
training frames with the most objects, augmented (2,064 to 2,169 positives). Peak 2,349 MiB of the
3,105 MiB budget; the mask loss no longer sets the peak. Smoke run passed; full run restarted.

## D-02: WasteYOLO-R18 again, with a schedule that ends inside the run (planned 2026-11-15)

**Question.** D-01's WasteYOLO-R18 stopped early at epoch 55 of 100 with its learning rate still at
0.0045 of 0.01: the low-rate end of the cosine schedule, where detectors usually gain their last
points, never came. Does the same network gain when the schedule is allowed to finish?
**Setup** (fixed before the run; approved by the student on 2026-11-15). New run `wasteyolo_r18_e60`
in `configs/detect.yaml`: identical network, data, augmentation and settings, 60 epochs (as
RetinaNet-R18), cosine schedule over those 60 epochs, early stopping off. The first run stays as it
is. About 1.5 GPU hours.
**Decision rule** (unchanged from D-01). The epoch kept inside each run and the detector kept among
all three runs are chosen on validation mAP@0.5:0.95 only. If the rerun is not better on
validation, the first run stays selected; its test numbers are reported either way. If the
selection changes, the stages `evaluate` and `robustness` use the new detector (they read
`models/detect/selected.json`), and they run after `detect` in the same `train.bat` call.
**Result** (run 2026-11-15, 19:06 to 20:55; `reports/detect/`). No gain. The rerun's validation
mAP@0.5:0.95 peaked at epoch 25 (0.331, learning rate 0.0068) and then fell to 0.312 at epoch 60,
while its training loss kept falling (38.3 to 29.8): in the low-rate end of the schedule the network
fits the training frames better and the validation frames worse.

| run | epoch kept | val mAP@0.5:0.95 | val mAP@0.5 | test mAP@0.5 | test mAP@0.5:0.95 | test purity error (points) |
|---|---|---|---|---|---|---|
| `wasteyolo_r18` (D-01) | 30 of 55 | **0.337** | 0.454 | 0.455 | 0.332 | 5.0 |
| `wasteyolo_r18_e60` | 25 of 60 | 0.331 | 0.452 | 0.452 | 0.331 | 5.1 |

**Decision** (by the rule above). The first run stays selected (`models/detect/selected.json`
unchanged), so `evaluate` and `robustness` use the same detector as before. Reading: the early stop of
D-01 did not cut off a gain; on 3,590 training frames the best weights come in the middle of the
schedule. The difference between the two runs (0.006 on validation) is of the size one would expect
from a second seed, so it is not read as an effect of the schedule.

## S-01: segmentation, full run (2026-11-14 to 2026-11-15)

**Question.** How well does the multi-task WasteYOLO-R18 outline objects on ZeroWaste-f (4 classes),
and how close is its area purity of the cardboard stream to the annotated masks?
**Setup.** `train.bat segment`, configuration `configs/segment.yaml`, ImageNet backbone, 2,999
training frames. Epoch kept: best mean of validation mask mAP@0.5:0.95 and mIoU. The run was
interrupted twice from outside (problem 19) and resumed from its checkpoint at epoch 38; it stopped
early after epoch 65 of 100 (2026-11-15, 21:57). Test frames evaluated once. Report: `reports/segment/`.

| split | box mAP@0.5 | mask mAP@0.5 | mask mAP@0.5:0.95 | mIoU (4 classes) | mean Dice | area-purity error (points) |
|---|---|---|---|---|---|---|
| val (epoch 40 kept) | 0.353 | 0.349 | 0.203 | 0.305 | 0.417 | |
| test | 0.406 | 0.418 | 0.261 | 0.367 | 0.508 | 12.1 (median 6.2, bias +4.0) |

**Reading.** `cardboard` (3,449 test objects) and `soft_plastic` reach IoU 0.55 to 0.56; `rigid_plastic`
(IoU 0.15) and `metal` (0.21, 63 objects) are the weak classes, as in detection. The test split scores
higher than validation on every measure; the splits are different stretches of the line, so the
difference says more about the frames than about the model. The area-purity error is skewed: half
the frames are within 6.2 points, but the 95th percentile is 46.7 (frames with few, large objects).
**Decision.** None needed: there is one segmentation model, and `docs/DESIGN.md` section 8 set no mIoU
target before the run; these numbers become the reference.

## V-01: conditional VAE and the rare-class study (2026-11-15 to 2026-11-16)

**Question.** Does the conditional VAE draw crops that look like their class, and does adding its
samples of the rare classes (metal, cardboard, pet_oleo) to the training crops help WasteCNN?
**Setup.** `train.bat vae`, `configs/vae.yaml`, fixed before the run: 15,225 real training crops at
64x64, beta warmed up over 20 epochs; rare-class study with 1 synthetic crop per real rare crop, 2
seeds, 40 epochs, WasteCNN reference settings (balanced class weighting); validation and test on real
crops only. The first attempt diverged in epoch 1 (problem 20); the log-variance bound was added.
Report: `reports/vae/`.
**Result.** VAE kept at epoch 76 of 96 (early stop), validation reconstruction 6,825.5, KL 100.9.
Samples labelled as their class by the selected WasteCNN: 0.127 on average (chance 0.125); `pead`
0.953, every other class 0.047 or less. The samples are blurry blobs (figure `vae_samples.png`).

| seed | test macro-F1, real only | real + samples | difference (95% interval, objects resampled) | test F1 metal | test F1 pet_oleo |
|---|---|---|---|---|---|
| 20261112 | 0.478 | 0.543 | +0.065 (+0.044 to +0.085) | 0.249 to 0.396 | 0.410 to 0.626 |
| 20261113 | 0.466 | 0.534 | +0.068 (+0.041 to +0.094) | 0.241 to 0.427 | 0.379 to 0.545 |

**Reading.** Adding the samples raised test macro-F1 with both seeds, mostly through the rare
classes. The design does not say why: the samples are not recognisable as their class, and adding
them also roughly halves the loss weight of each real rare-class crop, while this network is known to
gain 0.080 macro-F1 from dropping class weighting (C-02, C-04). The generated report first said "the
samples helped"; on 2026-11-16 its wording was corrected in `tools/run_vae.py` and the report was
rebuilt from the saved `results.json` (no number changed).
**Open.** A control run with copies of the real rare crops in place of the samples (same counts, so
the same loss weights) would separate the content of the samples from the reweighting (Wrong, found on 2026-11-16:
copies keep each real image's effective weight; V-02 uses a reweighting control instead.) About 15
minutes of GPU time plus a small code change; needs the student's approval.

## E-01: end-to-end evaluation of the application chain (2026-11-16)

**Question.** Does the whole chain (JPEG read, detector, tracker, stream monitor, drawing) meet the
speed and memory targets, how well does the tracker count objects, and how does the LSTM forecaster
do on detector output instead of annotations?
**Setup.** `train.bat evaluate`, SortWaste test split only; detector `wasteyolo_r18` at its quality-
control score threshold 0.7 (chosen on validation in D-01). Report: `reports/benchmarks/`.
**Result.**
- Speed: 44.4 frames/s on the GPU in float32 (median 21.2 ms per frame, 95th percentile 31.5),
  39.0 in float16, 7.7 on the CPU. Peak GPU memory allocated by PyTorch 110 MiB (the CUDA context is
  not included). Both provisional targets are met (15 frames/s, 1.5 GB).
- Counting: 1,199 objects counted against 839 annotated (+43%; +76 to +102 per scene), so tracks
  break apart. Unique-object purity stays close to the annotated value (67 against 68%, 71 against
  75%, 80 against 77%, 64 against 68%). **`metal`: 16 annotated, 0 counted**; `cardboard` 14 against
  7. At the threshold 0.7 the chain does not count a single metal object in the test scenes,
  consistent with the detector's low metal scores (best-F1 threshold for metal 0.035 in D-01).
- Forecaster, purity error of the next 2 s: LSTM on annotations 6.37 points, LSTM on detections
  11.39, persistence on detections 8.23. On detector features the LSTM is worse than persistence.
**Reading.** Speed is not the problem; counting and the rare contaminants are. Candidates for weeks
7 and 8, each a change that needs the student's approval: (a) a tracker that bridges missed frames,
(b) per-class score thresholds for the contaminants instead of one threshold, (c) training the
forecaster on detector features instead of annotations.

## R-01: robustness and error analysis (2026-11-16)

**Question.** How much do the selected detector (`wasteyolo_r18`) and classifier (GoogLeNet) lose
under image corruptions and on another plant, and where does the detector fail?
**Setup.** `train.bat robustness`, `configs/robustness.yaml` (approved 2026-11-15); test splits only,
nothing chosen from them. Report: `reports/robustness/`.
**Result.**

| condition | detector mAP@0.5 (clean 0.455) | classifier macro-F1 (clean 0.655) |
|---|---|---|
| brightness x0.5 / x1.5 | 0.406 / 0.362 | 0.616 / 0.504 |
| blur sigma 1.5 / 3.0 | 0.369 / **0.179** | 0.464 / **0.184** |
| noise sigma 8 / 16 | 0.452 / 0.401 | 0.471 / 0.206 |
| JPEG quality 30 / 10 | 0.436 / 0.291 | 0.570 / 0.354 |

- Another plant: folded into the shared coarse streams, the detector's mAP@0.5 falls from 0.323 on
  SortWaste test frames to 0.057 on ZeroWaste-f.
- Error analysis at the quality-control threshold 0.7: recall 0.369 for medium and 0.524 for large
  objects. Of the 215 annotated `metal` boxes, 3% are detected as metal, 26% as `ecal` and 62% are
  missed; `cardboard` 7% found, 70% missed. 564 detections overlap no annotated object.
**Reading.** Blur is the largest risk for both networks, then strong JPEG compression; the
classifier, which sees crops at 128x128, is hit harder by noise than the detector. The detector does
not carry to another line without new training data. The metal row explains the zero metal count of
E-01: metal is mostly missed or taken for `ecal`. A per-class threshold would help only partly: even at
the threshold that is best on test (an optimistic bound), metal F1 is 0.279, recall 0.260
(`reports/detect/` section 3).

## V-02: the reweighting control of the rare-class study (planned 2026-11-16)

**Question.** V-01 found that adding VAE samples raised test macro-F1 by 0.067, but adding them also
lowers the balanced loss weight of every real rare-class crop. Is the gain the samples' content or
the reweighting?
**Design correction.** The student approved "copies of the real rare crops instead of samples". On
writing it I found that copies do not reproduce the reweighting: each copied crop has half the
weight but is seen twice, so the effective weight of every real image is unchanged. The control that
matches the reweighting exactly is a run on the real crops only with each rare class's weight
scaled by n / (n + s) (n real, s synthetic crops; 0.5 here). It costs the same; it is used instead,
and the student is told.
**Setup** (fixed before the run). `tools/run_vae.py`, variant "real only, rare-class weights as with
samples", same seeds, settings and test crops as V-01; `wsc/train/classifier.py` gained an optional
per-class weight scale (unset for every other run). Finished V-01 runs with an unchanged
configuration are not trained again. Readings generated from the paired intervals: samples minus
control (the samples' content at equal weighting), control minus real only (the reweighting alone).
**Result** (run 2026-11-16, 00:42 to 00:54; the four V-01 runs were reused, two control runs trained).

| seed | real only | real + VAE samples | control | samples minus control (95% interval) | control minus real only |
|---|---|---|---|---|---|
| 20261112 | 0.478 | 0.543 | 0.542 | +0.001 (-0.026 to +0.027) | +0.064 (+0.036 to +0.092) |
| 20261113 | 0.466 | 0.534 | 0.560 | -0.026 (-0.056 to +0.006) | +0.093 (+0.057 to +0.125) |

Test macro-F1 per crop. Per class the picture is mixed (metal F1 0.40 / 0.43 with samples against 0.34 /
0.34 for the control; cardboard and pet_oleo the other way), on 16, 14 and 9 test objects.
**Reading.** At equal weighting of the real crops the VAE samples add nothing measurable; lowering
the rare classes' loss weight alone gives the whole gain of V-01. This agrees with V-01's
conditional check (samples recognised at chance level) and with C-02 / C-04 (this network gains from
less class weighting). The VAE is kept as the course's generative component with a visualised
latent space; it is not claimed to help the classifier.

## Q-01: quality-control settings chosen on validation (planned 2026-11-16)

**Question.** Candidates (a) to (c) of 2026-11-16, approved by the student: can per-class score
thresholds, a better tracker and a forecaster trained on detector features fix the weaknesses E-01
found (0 of 16 metal objects counted, +43% over-count, LSTM worse than persistence on detections)?
**Setup** (fixed before the run; `configs/qc.yaml`, new stage `qc`, `tools/run_qc.py`). The selected
detector's detections on every SortWaste frame, made once by the application's detector code down
to score 0.05. All choices on the 4 validation scenes; the test scenes are scored once afterwards.
- (b) Per class, the threshold (0.05 to 0.90) with the best validation F1 at IoU 0.5. Rule: replaces
  the single threshold 0.7 if the validation purity error (5 s windows) is not higher.
- (a) Diagnosis first: the tracker on the annotated boxes (control), the share of boxes duplicated
  under another class, and the count error split into broken tracks, tracks on nothing and missed
  objects. Then 48 combinations (class-agnostic NMS off / 0.7 / 0.5, motion prediction off / on,
  max_age 2 / 5, iou_match 0.3 / 0.1, min_hits 2 / 3). Rule: lowest validation count error, ties to
  the fewest changes from the default.
- (c) The stage-"lstm" LSTM, unchanged architecture and training settings, 3 seeds, trained on
  features made from the detections with the chosen settings (targets from the annotations). Rule:
  the application uses it if its validation purity error on detector features is lower than the
  annotation-trained LSTM's. Caveat known in advance: the detector is better on its own training
  frames, so these features are cleaner than at run time; the stage measures by how much.
The application and the stage `evaluate` read the result (`models/qc/selected.json`).
**Result** (run 2026-11-16, 00:56 to 00:59, then `evaluate` to 01:00; `reports/qc/`, `reports/benchmarks/`).
By the rules, all three changes were adopted; the test scenes show what each one does.

| | before (E-01) | after (Q-01, test) |
|---|---|---|
| (b) thresholds | single 0.7 | per class: pet 0.55, pead 0.15, mixed_plastic_soft 0.2, ecal 0.65, metal 0.05, cardboard 0.05, mixed_plastic_rigid 0.35, pet_oleo 0.4 |
| window purity error (points) | 4.99 (bias -3.2) | **3.96** (bias +2.3) |
| contamination alerts (4 due) | 10 raised, **4 found** | 2 raised, **1 found** |
| (a) tracker | default | cross-class duplicates dropped above IoU 0.7, motion on, max_age 2, iou_match 0.3, min_hits 3 |
| objects counted (839 annotated) | 1,199 (+43%) | 699 (-17%) |
| `metal` counted (16 annotated) | 0 | 0 |
| unique-object purity, mean gap to annotated | 3.0 points | 4.3 points |
| (c) purity error of the 2 s forecast on detections | LSTM 11.39, persistence 8.23 | LSTM trained on detections **7.83**, persistence 7.83, LSTM trained on annotations 10.91 |

**Reading.**
- (b) The per-class thresholds make the purity estimate more accurate but shift its bias from
  under- to over-estimating purity, so contamination alerts are raised less: 1 of 4 due alerts on
  test, 1 of 3 on validation (all of them with the single threshold). The rule, fixed before the
  run, looked at purity error only; it did not weigh alerts. This is the same trade as C-04.
- (a) Diagnosis on validation: the tracker breaks tracks even on the *annotated* boxes (2,269
  counted for 866 objects with the default settings). The same object overlaps itself between
  consecutive frames with a median IoU of 0.25 (59% of 12,199 pairs below the matching IoU 0.3): at
  5 frames per second the belt moves an object about half its size per frame. Motion prediction
  helps little (2,035 on the annotated boxes), because a track needs one IoU link before it has a
  velocity. The chosen settings reach a near-right total mainly through `min_hits` 3, which drops
  short tracks: on validation 318 broken tracks and 44 tracks on nothing against 391 missed
  objects, i.e. errors that cancel. 7.1% of the counted boxes duplicate a higher-scoring box of
  another class.
- Metal: at threshold 0.05 the detector keeps 189 metal boxes on the validation frames (149 after
  the cross-class rule), but of the 128 tracks holding one, 108 are too short to count (typically 1
  metal detection each), 19 are counted as another class by the score vote, 1 as metal. The metal
  problem is a tracking problem first (scratchpad scripts, validation only).
- (c) Retraining on detector features removes most of the damage the detector's errors did to the
  annotation-trained LSTM (10.91 to 7.83 points) but only ties persistence on test (better on
  validation, 7.34 against 9.00), and its alert F1 on test is 0. The detector's pooled F1 is 0.95 on
  its own training frames against 0.56 to 0.60 on new ones, so the forecaster trains on far cleaner
  inputs than it meets.
**Open** (each needs the student's decision): whether the application should keep the per-class
thresholds (better purity estimate) or return to the single threshold (all due alerts raised);
a tracker that compensates the belt's motion (one shift per frame for all objects, estimated from
the frame) instead of per-track IoU, which the diagnosis points to.

---

## Q-02: the student's two decisions on Q-01, and a tracker that follows the belt (planned 2026-11-16)

**Decisions** (the student, 2026-11-16, on the two open items of Q-01).
- Thresholds: the application returns to the single score threshold 0.7 of the stage `detect`. Why:
  raising due alerts is the controller's purpose (the reasoning of C-04), and the per-class
  thresholds raise fewer of them already on validation (1 of 3 due, against 3 of 3); the test
  alerts are not needed for the decision. The per-class thresholds are still computed and reported
  (`configs/qc.yaml`, `thresholds.use: single`).
- (e) Build a tracker that compensates the belt's motion, chosen on validation like (a).
**Design check before the code** (annotations of train and val only, scratchpad script): between
consecutive frames, the median displacement of the annotated objects is 60 px per frame to the left
on every scene (spread of the per-frame shift about 2 px); after removing each frame's median shift,
an object's own displacement is 4% of its size at the median (20% at the 90th percentile). One shift
per frame describes the motion; the per-track IoU of Q-01 was chasing a 60 px jump on objects of
about 90 px.
**Setup** (fixed before the run; `configs/qc.yaml`, `tools/run_qc.py`, `wsc/quality_control/tracker.py`).
- Tracker option `motion: belt`. Per frame, one shift for all objects, from the boxes of the
  previous frame and this one (after the thresholds and the duplicate rule): every pair of a
  previous and a current box proposes its centre displacement; a proposal scores the summed IoU of
  the previous boxes moved by it with their best current box, counting overlaps of at least 0.5;
  the best proposal is refined to the median displacement of the boxes it matched. With fewer than
  2 boxes matched, the frame keeps the last shift (zero at the start). A track is expected at its
  last box moved by the shifts since then; matching is the greedy IoU of before. The constants
  (overlap 0.5, 2 boxes) are fixed, not tuned.
- Grid: motion off / per track / belt, with the 16 settings of Q-01 for each (72 combinations).
- Rule, changed from Q-01: the lowest validation sum of broken tracks + tracks on nothing + missed
  objects (count errors that cannot cancel), ties to the fewest changes from the default. Why: in
  Q-01 the chosen setting reached its low count error by cancellation (318 + 44 extra against 391
  missed, on validation). Both trackers are judged by this rule; the total count error is reported.
- Forecaster: the Q-01 rule, retrained on features from the single threshold and the new tracker.
- The stage reports the shift fit on validation and the belt tracker on the annotated boxes (the
  control of Q-01: 2,269 counted for 866 objects). Then `evaluate` is run again.
- The Q-01 outputs (`reports/qc/`, `models/qc/selected.json`) are in commit `008252f`.
**Smoke run** (2 scenes per split, 18:00): every part ran; on the annotated boxes of 2 validation
scenes the belt tracker counted 414 objects for 413 (the default IoU tracker 1,169).
**Result** (run 2026-11-16, 18:00 to 18:03, then `evaluate` to 18:04; `reports/qc/`, `reports/benchmarks/`;
251 tests pass, none skipped).

| | Q-01 (test) | Q-02 (test) |
|---|---|---|
| thresholds | per class | single 0.7 (the student's decision) |
| window purity error (points) | 3.96 | 4.99 |
| contamination alerts (4 due) | 1 found, 1 false | **4 found**, 6 false |
| tracker | IoU, motion per track, min_hits 3 | **belt shift**, duplicates dropped above IoU 0.7, max_age 5, iou_match 0.1, min_hits 2 |
| objects counted (839 annotated) | 699 (-17%) | 713 (-15%) |
| broken tracks / tracks on nothing / missed | not measured on test | 22 / 64 / 212 |
| unique-object purity, mean gap to annotated (rounded per-scene percentages, as in Q-01) | 4.3 points | 2.0 points |
| `metal` counted (16 annotated) | 0 | 1 |
| forecast purity error on detections: LSTM trained on detections / persistence | 7.83 / 7.83 | **7.12** / 8.27 |
| end-to-end speed, best of fp16 / fp32 on the GPU | 50.3 frames/s | 44.2 frames/s |

**Reading.**
- The belt model holds: on validation the shift estimated from the detections alone is within
  10 px of the annotations' shift in every frame (median error 1.3 px; no frame fell back to the
  last shift). On the annotated boxes the belt tracker counts 867 objects for 866 (9 broken tracks,
  8 missed), against 2,269 for the default IoU tracker: tracking is no longer the problem.
- Validation, best setting of each motion option by the new rule (errors that cannot cancel): off
  660, per track 464, belt 284 (16 broken tracks, 70 on nothing, 198 missed). The test scenes rank
  them the same way (628, 457, 298). On test the remaining error is mostly missed objects (212),
  which is the detector's recall at the threshold 0.7, not the tracker.
- Per class on test the belt tracker counts pet 177 of 178, ecal 201 of 204, mixed_plastic_rigid 80
  of 81 and pet_oleo 9 of 9; the shortfalls are the classes the detector finds poorly at 0.7: pead
  146 of 217, mixed_plastic_soft 92 of 120, cardboard 7 of 14, metal 1 of 16. Metal is now a
  detection problem: at 0.7 the detector's validation recall for metal is 0.09. The per-class
  thresholds would raise it (metal threshold 0.05, recall 0.31) but cost the due alerts, which is
  the trade the student decided.
- The forecaster retrained on the new features beats persistence on the purity error (7.12 against
  8.27 on test; 7.31 against 10.04 on validation), but its alert F1 on test is lower (0.28 against
  0.38).
- Speed: the tracker and monitor take 1.3 to 1.8 ms per frame (0.9 to 1.3 before, Q-01). The
  detector did not change, yet its median time moved from 14.4 to 15.0 ms (GPU fp32), 17.6 to
  21.2 ms (GPU fp16) and 126.9 to 118.7 ms (CPU): run-to-run variation on the laptop, which is
  most of the drop in frames per second. Both targets are still met (44.2 frames/s, 110 MiB).

## X-01: Grad-CAM for the crop classifiers, and whether its heatmaps can be trusted (2026-11-17)

**Question.** The student asked for explanations on the live dashboard (2026-11-17). Grad-CAM can
be computed for any convolutional classifier, but does its heatmap point at what the network uses,
or would any region of the same size do as well?
**Setup** (fixed before the run; `configs/explain.yaml`, `tools/run_explain.py`,
`wsc/explain/gradcam.py`). The two fine-tuned classifiers the stage `classify` selected
(`resnet18_imagenet_lr0.01`, `googlenet_imagenet_lr0.03`); Grad-CAM on the last stage (4 x 4 for a
128 x 128 crop, where it equals the class activation map exactly, unit-tested) and on the stage
before it (8 x 8, an approximation). Deletion test: the 10, 20, 30 or 50% of each crop the heatmap
of the predicted class ranks highest is replaced by the ImageNet mean colour and the probability of
that class read again; the control replaces a region of the same area and the same blob shape,
from a random map on the same grid. Keep test: the mirror image. All 3,384 validation and 3,314 test
crops; 95% intervals from 2,000 resamples of whole objects. Rule for the stage the dashboard shows
first: the larger mean advantage over the random region on **validation** at 20%. Nothing is trained.
**Result** (`train.bat explain`, 2026-11-17, about 9 minutes on the GPU; `reports/explain/`; the
same numbers as the first run of the stage's code that morning). Test crops, 20% replaced:

| classifier | heatmap of | probability lost: heatmap region | random region | difference (95% interval) |
|---|---|---|---|---|
| ResNet-18 | last stage | 0.221 | 0.084 | +0.137 (+0.126 to +0.149) |
| ResNet-18 | stage before | 0.250 | 0.151 | +0.098 (+0.088 to +0.110) |
| GoogLeNet | last stage | 0.291 | 0.108 | +0.183 (+0.170 to +0.197) |
| GoogLeNet | stage before | 0.230 | 0.188 | +0.043 (+0.031 to +0.054) |

- Validation decided the stage shown first: last stage +0.139, stage before +0.057 (mean of the two
  classifiers): **the last stage** (`models/explain/selected.json`).
- Case bank for the dashboard where the prepared data are absent: 194 test crops (per classifier 40
  confident errors, 40 uncertain, 3 correct per class), `models/explain/case_bank.npz`, 6.7 MiB.
**Reading.** Every heatmap removes more of the predicted class's probability than a random region of
the same area, and every interval excludes zero, so the heatmaps point at evidence the networks use.
The coarse last-stage maps beat the finer maps of the stage before, most clearly for GoogLeNet
(+0.183 against +0.043): finer is not more faithful here. The test compares with chance only; it
does not show that a heatmap is the best explanation, and the grey fill is unlike anything in
training (the random control shares that flaw, so the difference stands). The heatmaps explain the
crop classifiers; the application labels objects with the detector, so on the belt they are a
second opinion. A separate check (`tests/test_dashboard_explain.py`) cuts six stored test crops
again from their raw frames with the dashboard's own crop code and gets them pixel for pixel, so
the objects the dashboard explains are cut the way the classifiers were trained.

## O-01: an unknown-object check, on held-out classes and on TACO (2026-11-18 to 19)

**Question.** The student asked (2026-11-18) for a pathway that flags objects of no SortWaste class
for inspection instead of forcing them into one, evaluated on held-out categories with the AUROC and
the false rejection rate; low confidence alone was expected not to be enough.
**Setup** (fixed before the run; `configs/openset.yaml`, `tools/run_openset.py`,
`wsc/quality_control/openset.py`). Four scores from one pass of the selected GoogLeNet over an
object's crop: max softmax, energy, Mahalanobis distance of the 1,024 penultimate features (class
means, one shared covariance from the training crops), distance to the 10th nearest training crop
(kNN, cosine). (d) In-domain: GoogLeNet trained 8 times with the settings of
`googlenet_imagenet_lr0.03`, each without one class (approved by the student, about 80 GPU minutes).
Rule: the score with the best mean **validation** AUROC (left-out class against the other 7) is used;
threshold at 5% false rejection of the known validation crops; a track is flagged by the mean score of
its crops. TACO (the local copy, 715 photos) test only: 8 unknown categories and, as a control, 5
categories of known classes; crops from the annotated boxes, cut like the training crops. Bootstrap
1,000 resamples of objects (SortWaste) and photos (TACO).
**Result** (`train.bat openset`; first run 00:05 to 01:35 on 2026-11-19 failed in its last step,
problem 33; the rerun 01:36 to 01:48 skipped the finished trainings; `reports/openset/`). Mean over the
8 left-out classes, validation / test AUROC: max softmax 0.629 / 0.641, energy 0.631 / 0.645,
Mahalanobis 0.637 / 0.629, **kNN 0.697 / 0.679 (chosen)**. Test AUROC of kNN per left-out class: `pet`
0.534, `pead` 0.723, `mixed_plastic_soft` 0.657, `ecal` 0.631, `metal` 0.793, `cardboard` 0.712,
`mixed_plastic_rigid` 0.630, `pet_oleo` 0.756. Full classifier, threshold 0.6494: known test crops
flagged 6.1% of 3,314, known test objects 3.2% of 839 (metal 2 of 16). TACO (431 photos, 399 unknown and
481 known objects), kNN: (a) SortWaste test vs TACO unknown 0.809 (0.770 to 0.846), (b) TACO known vs
TACO unknown 0.608 (0.553 to 0.662), (c) SortWaste test vs TACO known 0.765 (0.742 to 0.788); flagged
at the threshold: TACO unknown 38.8%, TACO known 17.3%. The detector boxes 0 to 4% of the TACO objects
at its threshold (at most 12% at 0.3). The check adds 26.4 ms per frame (median, 95 test frames, GPU).
**Reading.** A feature-space distance beats low confidence in-domain, as the student expected, but
every score is weak (mean test AUROC below 0.7). On TACO most of the separation comes from the
background, not the object ((c) 0.765 against (a) 0.809), and the detector does not box litter on the
ground at all, so TACO cannot show what the pathway would catch on the belt. The check is a prompt to
inspect, never a guarantee; a real test needs unknown objects filmed on the belt.

## A-01: active learning, the review queue simulated on the validation scenes (2026-11-19)

**Question.** The student asked (2026-11-18) for a system that improves from operator feedback:
uncertain detections queued, corrected by a person, added to a verified dataset, and a retraining
experiment comparing performance before and after.
**Setup** (fixed before the run; `configs/active.yaml`, `tools/run_active.py`,
`wsc/quality_control/review.py`). Uncertain = detector score at least 0.3 and below the class
threshold (0.7). No operator labels exist yet, so the annotations stand in for the operator (approved
by the student): a detection overlapping an annotated object at IoU 0.5 or more takes its class. Pool:
the 780 validation frames, detections on the 13 objects shared with test removed. B: one crop per
uncertain object, its lowest-scoring detection; C: as many objects drawn at random from all matched
pool detections, one each; A: none. Each fine-tunes `googlenet_imagenet_lr0.03` from its weights for 5
epochs at lr 0.003 (class weighting and augmentation as selected), the last epoch kept, seeds 20261112
and 20261113. Test macro-F1 per crop; paired bootstrap over test objects, 2,000 resamples.
**Result** (`train.bat active`, 2026-11-19, 01:53 to 02:08; `reports/active/`). Pool: 13,379
detections, 5,086 uncertain, 1,357 of them on no annotated object; detector class wrong for 50.0% of
the matched uncertain detections and 20.6% of the counted ones; budget 704 objects. Test macro-F1:
before 0.655; A 0.655 / 0.658; B 0.652 / 0.661; C 0.643 / 0.657. B - A -0.002 (-0.015 to +0.011) /
+0.003 (-0.010 to +0.016); B - C +0.009 (-0.000 to +0.018) / +0.005 (-0.003 to +0.013); C - A -0.011
(-0.024 to +0.003) / -0.001 (-0.014 to +0.013).
**Reading.** No measurable gain from 704 corrected uncertain crops (4.6% more training crops) on the
crop classifier; uncertain crops are slightly ahead of random ones in both seeds but neither interval
excludes zero. The queue is informative (half of the uncertain detections are misclassified), but the
model that would profit is the detector, which needs corrected boxes, not crop labels. The operator was
simulated and never errs: a real one cannot do better than this.
