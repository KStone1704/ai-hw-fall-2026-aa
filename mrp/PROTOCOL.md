# A First-Order View of Adversarial Transfer on MNIST

## Scope fixed before the new FGSM analysis

Client date: December 1, 2026. This is an exploratory course project, not a new blind benchmark or a claim of a new transfer mechanism. The November 15 MI-FGSM, random-noise and background results were already seen. Background sensitivity is a previously observed diagnostic, not a newly preregistered discovery.

Research question: for three frozen MNIST classifiers, how well does the clean-input directional derivative predict the change in a target's cross-entropy under a source-generated FGSM perturbation, and where does this local explanation stop being useful?

## Anticipated results

H1. For sufficiently small perturbations, the actual target loss change should agree reasonably with `g_target dot delta_source`. This predicts a change in loss, not necessarily a classification error. Use the actual clipped perturbation in the dot product.

H2. The normalized first-order prediction error is expected to be larger at epsilon 0.15 than at 0.005 for most source-target pairs. This is an empirical expectation, not a monotonicity theorem for every image or intermediate epsilon.

H3. Positive predicted loss change is insufficient for misclassification. Report loss-change diagnostics and attack success separately. Do not assert a universal CNN/MLP/Transformer robustness ordering from architecture names or clean accuracy.

The previously measured momentum and background observations are supporting context. No new hypotheses or model selection will use the new test results.

## Fixed models and training provenance

Reuse exactly the three validation-selected October 25 checkpoints. MLP: trial 6, epoch 8, 100975 parameters. CNN: trial 5, epoch 5, 101129 parameters. Transformer: trial 5, epoch 8, 100970 parameters. All were trained from scratch on 55000 MNIST training images, with the same 5000-image fixed held-out validation split and seed 42. Each architecture received six AdamW trials (three learning rates crossed with two weight decays), batch size 256, at most eight epochs and patience three. No augmentation, adversarial training, scheduler, pretraining or multiple-seed study. These are bounded-search checkpoints, not architectural optima or evidence of convergence.

Normalization fitted on the 55000 training images only: mean 0.13067043953945248, standard deviation 0.30812228107625567. Pixel perturbations operate in raw [0,1] space, with normalization inside the classifier wrapper. Parameters stay frozen, evaluation mode stays active. No retraining or additional HPO in this study.

## Data and attack

Official MNIST test split, 10000 images. Analyze the fixed intersection that all three models classify correctly (previously 9574 images), in original test-index order. Record index and raw-data hashes. This selected population excludes baseline errors and does not represent all test images.

FGSM epsilons: 0.005, 0.01, 0.05, 0.15. Untargeted true-label cross-entropy objective. One source-only gradient step, clipped to [0,1]. No random starts, restarts or target feedback in generation. Target gradients are used only for offline diagnostics, never to choose the attack, epsilon, checkpoint or sample.

Control: one seeded random-sign realization per image, shared across epsilon values, also clipped to [0,1]. Noise seed 20261201. Measure actual L-infinity, L2 and mean pixel shift. Equal L-infinity budgets do not equalize energy or brightness.

## Outputs and definitions

For each epsilon/source/target, report target error over all common clean-correct images, source error, joint errors, and conditional target error among source successes (with its changing denominator). Primary comparisons use the fixed common denominator.

Per-image predicted loss change: `sum(g_target * (adversarial - clean))`. Actual change: `CE(target(adversarial), y) - CE(target(clean), y)`. Report Pearson correlation, mean prediction/actual change, root mean square residual divided by RMS actual change, and directional sign agreement where both magnitudes exceed 1e-7. Do not use loss prediction as a calibrated classifier of attack success. Descriptive statistics only, with no seed-level uncertainty claim.

Reuse the November 15 I-FGSM/MI-FGSM summary only after verifying the checkpoint hashes, common-index hash, clean counts and normalization match. Its ten-step settings are clean start, alpha epsilon/4, no restarts, momentum 0 versus 1. Comparing FGSM with MI-FGSM changes the optimization budget and cannot isolate momentum.

## Deliverables and limits

One short English PDF presentation with a one-slide tl;dr, limited related work, theory/expectations, reproducible method, measured results, limitations and clickable code/reference links. Separate speaking notes and code upload package with the existing Codex acknowledgment. Prepare locally; do not publish or submit.

Limits: one seed/checkpoint per architecture, reused test set, small MNIST models, bounded earlier training, non-matched corruption energy, no semantic or manifold-distance certification. Observations concern these fixed functions. No architecture-causal or general robustness claim.

This project was completed with assistance from OpenAI Codex.
