# A First-Order View of Adversarial Transfer on MNIST

MSCS2201 Mini Research Problem. Tianyi Wu. December 2026.

The presentation combines actual digit images with explicit attack/loss formulas, independent validation-tuning details, an editable error heatmap and attack-comparison charts. Its public-facing title is *Can One Trick Fool Three Networks?* The underlying experiment and all measured result arrays are unchanged from the first draft.

This is a small replication and exploratory study, not a new attack or an architectural robustness benchmark. The question is whether a target's clean-input directional derivative predicts its loss change under a source-generated FGSM perturbation.

## Main findings

- With epsilon 0.005, the Pearson correlation between predicted and actual per-image loss change ranges from 0.987 to 0.998 across the nine source-target pairs. High correlation does not imply exact calibration: normalized RMSE ranges from 0.087 to 0.291.
- The normalized first-order prediction error is larger at epsilon 0.15 than at 0.005 for all nine pairs. For CNN-source/Transformer-target, correlation falls from 0.997 to 0.293 and normalized RMSE rises from 0.116 to 0.967. The clean-input approximation is useful locally but inadequate for the larger perturbation.
- A positive loss prediction is not a misclassification prediction. At epsilon 0.005 for CNN-source/Transformer-target, 7273 images have positive predicted change but remain correctly classified. Only seven target errors occur among 9574 images.
- At epsilon 0.15, CNN-generated FGSM causes 33.61% Transformer error versus 25.65% for the new seeded random-sign control. These are target errors on a common denominator, not conditional source-success rates. Both models err on 15.13% of the common images, and the conditional target error among CNN successes is 40.17%.

## Limited related work

1. Goodfellow, Shlens and Szegedy (ICLR 2015), *Explaining and Harnessing Adversarial Examples*, Sections 3-4 and 8. Its linearization motivates FGSM and our directional-derivative baseline. We examine the approximation's numerical accuracy rather than propose a new theory. [Paper](https://arxiv.org/abs/1412.6572)
2. Tramer, Papernot, Goodfellow, Boneh and McDaniel (2017), *The Space of Transferable Adversarial Examples*, Sections 2-4 and the transferability counterexample. Their geometric experiments motivate separating local directions from decision-boundary crossing. We do not reproduce their adversarial-subspace dimensionality measurements or claim that transfer is inevitable. [Paper](https://arxiv.org/abs/1704.03453)
3. Demontis et al. (USENIX Security 2019), *Why Do Adversarial Attacks Transfer?*, Section 4, Eqs. 13-18, and the MNIST89 evasion experiments. Their analysis separates target vulnerability from gradient alignment and loss-landscape variability. Their L2 cosine result is not an exact formula for our clipped L-infinity attack; we directly use the actual perturbation in a dot product. We do not measure training-set variability. [Paper](https://www.usenix.org/conference/usenixsecurity19/presentation/demontis)

Method reference for the inherited extension: Dong et al. (CVPR 2018), *Boosting Adversarial Attacks with Momentum*, Section 3.1. Our prior experiment uses ten steps with projection and alpha=epsilon/4, rather than treating it as an exact reproduction of the paper's alpha=epsilon/T recipe. [Paper](https://arxiv.org/abs/1710.06081)

## Method

For source `s`, generate `x_adv = clip(x + epsilon * sign(grad_x CE(s(x), y)), 0, 1)`. For each frozen target `t`, compute `predicted_change = grad_x CE(t(x), y) dot (x_adv - x)` and compare it with `CE(t(x_adv), y) - CE(t(x), y)`. Target information is diagnostic only and never enters generation or selection.

The same 9574 official MNIST test images are correct under all three inherited classifiers. All primary error rates use that fixed denominator. The official test set and prior multi-step/corruption findings were already seen, so this is exploratory reuse. `PROTOCOL.md` records the expectations before the new FGSM measurement; its hash is in the run record.

The approximately 101k-parameter MLP, CNN and small patch Transformer are the exact October 25 validation winners, trained with one seed, 55000/5000 train/validation images, six AdamW configurations per architecture, and at most eight epochs. Training used no augmentation or adversarial examples. This study freezes them without retraining. Parameter matching and high clean accuracy do not establish equal convergence or capacity.

Architecture search was not performed. Each fixed model independently selected among learning rates {0.0003, 0.001, 0.003} crossed with weight decays {0, 0.0001}, using the same validation set. All selected learning rate 0.003. MLP selected decay 0.0001/epoch 8, CNN decay 0/epoch 5, and Transformer decay 0/epoch 8. These are bounded-search selections, not test-set optima.

The scatter predictions have no manual threshold or clipping. Confident clean predictions can yield small CE derivatives: `d loss / d logit_k = p_k - 1[k=y]`. A finite perturbation can leave the locally flat loss region. Curvature of CE and changing network gradients are possible contributors, and this study does not separate them.

## Reproduce

Use Python 3.12 and the versions in `requirements.txt` (the recorded environment used PyTorch 2.14.1, torchvision 0.29.1 and NumPy 2.3.5). The runner uses CPU and four threads. It does not install packages, download data or replace results automatically.

```sh
python -m pip install -r requirements.txt
python -m unittest test_study -v
python -c "from torchvision.datasets import MNIST; MNIST('data', train=False, download=True)"
python run_study.py --data data --output results-reproduced
```

`results/summary.json` contains all 48 epsilon/source/target rows (including random controls), perturbation measurements, hashes and example-selection records. `results/per_image.npz` contains the corresponding public MNIST indices/labels and diagnostic arrays. `results/run_protocol.json` records the environment and source hashes. The new output directory must not already exist.

`presentation_data.json` supplies the measured examples and chart inputs for the visual talk. Both scatter plots show the same uniform random subset of 500 common-clean-correct images, selected with NumPy seed 20261201 without outcome filtering. Their axes have different numeric ranges; the gray diagonal means perfect prediction. Displayed correlations still use all 9574 images. The background example is the first Transformer error among the original first256 common images after setting original zero pixels to 0.075. Examples illustrate outcomes and do not estimate frequency or certify human label invariance.

`prior_transfer_results.json` preserves the earlier ten-step I-FGSM/MI-FGSM and mask diagnostics. The runner verifies common-index and checkpoint hashes before relating the two studies. Those old results are explicitly reused, not freshly rerun or discovered in this project.

## Interpretation limits

One checkpoint/seed per architecture, a bounded original HPO budget, reused test data and only MNIST limit generalization. Equal L-infinity budgets do not match actual L2 or mean brightness. The background controls are non-causal diagnostics. No manifold distance or perceptual label-invariance measurement is made. No general CNN-versus-Transformer ranking or certified robustness follows. First-order loss prediction and classification error answer different questions.

## Presentation and code

[PDF presentation](https://github.com/KStone1704/ai-hw-fall-2026-aa/blob/main/mrp/AI_MRP_First_Order_Transfer.pdf)

[Code, checkpoints and results](https://github.com/KStone1704/ai-hw-fall-2026-aa/tree/main/mrp)

Repository publication and Canvas submission are separate steps. The presentation also requires an approximately ten-minute author talk during the final onground session.

## Assistance

This project was completed with assistance from OpenAI Codex.
