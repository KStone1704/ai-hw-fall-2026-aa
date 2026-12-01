"""Frozen-checkpoint FGSM transfer and first-order loss diagnostics."""

import argparse
import hashlib
import json
import os
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.nn import functional as F

from model import PixelsToLogits
from models import build_model

HERE = Path(__file__).resolve().parent
NAMES = ("mlp", "cnn", "transformer")
SELECTION = {"mlp": (6, 8), "cnn": (5, 5), "transformer": (5, 8)}
EXPECTED_SHA = {
    "mlp": "9d4fcfd673ed05693ea8c7ad7d4e01be0bd32e0bfc29755cd8b19570c4740278",
    "cnn": "71929266e56ebe925d9e5ca85b50de865ebfa4b3864b550671ad0828d1e3f1ba",
    "transformer": "e61a7921595ebee1a696427517d656ac3b1d511dcf62135e29bccbab2207b43f",
}
MEAN, STD = 0.13067043953945248, 0.30812228107625567
EPSILONS = (0.005, 0.01, 0.05, 0.15)
NOISE_SEED = 20261201
TOL = 1e-7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fgsm_from_gradient(clean, gradient, epsilon):
    """Attack generation depends on the source gradient only."""
    return (clean + epsilon * gradient.sign()).clamp(0, 1).detach()


def load_models(checkpoints):
    models, evidence = {}, {}
    for name in NAMES:
        trial, epoch = SELECTION[name]
        path = checkpoints / f"{name}-{trial}.pt"
        assert sha(path) == EXPECTED_SHA[name], f"unexpected checkpoint: {name}"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert (saved["model"], saved["trial"], saved["epoch"]) == (name, trial, epoch)
        assert saved["normalization"]["mean"] == MEAN
        assert saved["normalization"]["std"] == STD
        net = build_model(name)
        net.load_state_dict(saved["state_dict"], strict=True)
        models[name] = PixelsToLogits(net, MEAN, STD).eval().requires_grad_(False)
        evidence[name] = {"sha256": sha(path), "trial": trial, "epoch": epoch,
                          "parameters": sum(p.numel() for p in net.parameters())}
    return models, evidence


def summarize(predicted, actual, errors, source_errors, clean_margin):
    p, a = predicted.astype(np.float64), actual.astype(np.float64)
    corr = float(np.corrcoef(p, a)[0, 1]) if np.std(p) and np.std(a) else None
    residual_rms = float(np.sqrt(np.mean((p - a) ** 2)))
    actual_rms = float(np.sqrt(np.mean(a ** 2)))
    usable = (np.abs(p) > TOL) & (np.abs(a) > TOL)
    joint = int((errors & source_errors).sum())
    return {
        "count": len(a), "predicted_mean_loss_change": float(p.mean()),
        "actual_mean_loss_change": float(a.mean()), "pearson": corr,
        "rmse": residual_rms, "actual_rms": actual_rms,
        "normalized_rmse": residual_rms / actual_rms if actual_rms else None,
        "sign_agreement_count": int(((p[usable] > 0) == (a[usable] > 0)).sum()),
        "sign_eligible_count": int(usable.sum()),
        "sign_agreement": float(((p[usable] > 0) == (a[usable] > 0)).mean()) if usable.any() else None,
        "predicted_positive_fraction": float((p > TOL).mean()),
        "actual_positive_fraction": float((a > TOL).mean()),
        "target_error_count": int(errors.sum()), "target_error_rate": float(errors.mean()),
        "source_error_count": int(source_errors.sum()), "joint_error_count": joint,
        "conditional_target_error_given_source_error": joint / int(source_errors.sum()) if source_errors.any() else None,
        "positive_prediction_without_error_count": int(((p > TOL) & ~errors).sum()),
        "clean_margin_mean_for_target_errors": float(clean_margin[errors].mean()) if errors.any() else None,
        "clean_margin_mean_for_correct": float(clean_margin[~errors].mean()) if (~errors).any() else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=HERE / "checkpoints")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--prior-results", type=Path, default=HERE / "prior_transfer_results.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preserve it and choose a fresh directory")
    args.output.mkdir(parents=True)
    started = perf_counter()
    torch.set_num_threads(int(os.getenv("MRP_CPU_THREADS", "4")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    models, checkpoints = load_models(args.checkpoints)
    protocol = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "client_date": "2026-12-01",
        "epsilons": EPSILONS, "noise_seed": NOISE_SEED, "sign_tolerance": TOL,
        "checkpoints": checkpoints, "normalization": {"mean": MEAN, "std": STD},
        "source_sha256": {f: sha(HERE / f) for f in ("run_study.py", "models.py", "model.py", "PROTOCOL.md")},
        "prior_results_sha256": sha(args.prior_results),
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "torchvision": str(torchvision.__version__), "numpy": np.__version__,
                        "device": "cpu", "threads": torch.get_num_threads()},
        "new_analysis": "FGSM clipped directional-derivative diagnostics",
        "prior_seen": "November15 test/MI-FGSM/random/background results already explored",
        "attack_target_access": "none during generation; target gradients for offline diagnostics only",
    }
    dump(args.output / "run_protocol.json", protocol)
    data = torchvision.datasets.MNIST(args.data, train=False, download=False)
    x_all = data.data.unsqueeze(1).float() / 255
    y_all = data.targets
    with torch.no_grad():
        clean_logits = {name: torch.cat([model(x) for x in x_all.split(256)]) for name, model in models.items()}
    correct = {name: score.argmax(1) == y_all for name, score in clean_logits.items()}
    common = torch.stack(list(correct.values())).all(0)
    ids = common.nonzero().flatten()
    index_sha = hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest()
    prior = json.loads(args.prior_results.read_text())
    assert len(ids) == prior["common_clean_correct_count"] == 9574
    assert index_sha == prior["common_clean_index_sha256_int64le"]
    assert {k: int(v.sum()) for k, v in correct.items()} == prior["clean_correct_counts"]
    assert {k: v["sha256"] for k, v in checkpoints.items()} == {k: v["sha256"] for k, v in prior["checkpoints"].items()}
    assert prior["normalization"] == {"mean": MEAN, "std": STD}
    print(f"Verified inherited checkpoints and common clean-correct set: {len(ids)}/10000", flush=True)
    records, perturbations = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    rng = torch.Generator().manual_seed(NOISE_SEED)
    example_candidates = {}
    for pos, batch_ids in enumerate(ids.split(256)):
        clean, y = x_all[batch_ids], y_all[batch_ids]
        grads, clean_losses, margins = {}, {}, {}
        for name, model in models.items():
            x = clean.detach().requires_grad_(True)
            score = model(x)
            loss = F.cross_entropy(score, y, reduction="none")
            grads[name] = torch.autograd.grad(loss.sum(), x)[0].detach()
            clean_losses[name] = loss.detach()
            other = score.detach().clone()
            other.scatter_(1, y[:, None], -torch.inf)
            margins[name] = (score.detach().gather(1, y[:, None]).squeeze(1) - other.max(1).values)
        signs = (2 * torch.randint(2, clean.shape, generator=rng) - 1).float()
        for epsilon in EPSILONS:
            variants = {name: fgsm_from_gradient(clean, grad, epsilon) for name, grad in grads.items()}
            variants["random-sign"] = (clean + epsilon * signs).clamp(0, 1)
            for source, adv in variants.items():
                delta = adv - clean
                assert delta.isfinite().all() and delta.abs().max() <= epsilon + 1e-6
                assert adv.min() >= 0 and adv.max() <= 1
                flat = delta.flatten(1)
                for k, v in {"linf": flat.abs().max(1).values, "l2": flat.norm(dim=1),
                             "mean_shift": flat.mean(1)}.items():
                    perturbations[epsilon, source][k].append(v.numpy())
                with torch.no_grad():
                    scores = {name: model(adv) for name, model in models.items()}
                predictions = {name: score.argmax(1) for name, score in scores.items()}
                source_errors = predictions[source] != y if source in models else torch.zeros_like(y, dtype=torch.bool)
                for target in NAMES:
                    item = records[epsilon, source, target]
                    values = {
                        "predicted": (grads[target] * delta).flatten(1).sum(1),
                        "actual": F.cross_entropy(scores[target], y, reduction="none") - clean_losses[target],
                        "errors": predictions[target] != y, "source_errors": source_errors,
                        "clean_margin": margins[target], "prediction": predictions[target],
                    }
                    for k, v in values.items():
                        item[k].append(v.numpy())
                if source == "cnn" and epsilon == 0.15:
                    joint = source_errors & (predictions["transformer"] != y)
                    for kind, mask in {"transfer": joint, "source_only": source_errors & ~joint}.items():
                        if kind not in example_candidates and mask.any():
                            i = int(mask.nonzero()[0])
                            example_candidates[kind] = {
                                "test_index": int(batch_ids[i]), "label": int(y[i]),
                                "clean": clean[i].numpy(), "adversarial": adv[i].numpy(),
                                "delta": delta[i].numpy(),
                                "predictions": {k: int(v[i]) for k, v in predictions.items()},
                            }
        if (pos + 1) % 4 == 0 or (pos + 1) * 256 >= len(ids):
            print(f"FGSM diagnostics {min((pos+1)*256,len(ids))}/{len(ids)} ({perf_counter()-started:.1f}s)", flush=True)
    rows, arrays = [], {"test_indices": ids.numpy(), "labels": y_all[ids].numpy()}
    for (epsilon, source, target), values in sorted(records.items()):
        values = {k: np.concatenate(v) for k, v in values.items()}
        row = {"epsilon": epsilon, "source": source, "target": target,
               **summarize(values["predicted"], values["actual"], values["errors"],
                           values["source_errors"], values["clean_margin"])}
        if source == "random-sign":
            row["source_error_count"] = row["joint_error_count"] = None
            row["conditional_target_error_given_source_error"] = None
        rows.append(row)
        key = f"e{epsilon}_{source}_{target}"
        for k, v in values.items():
            arrays[key + "_" + k] = v
    noise = []
    for (epsilon, source), values in sorted(perturbations.items()):
        merged = {k: np.concatenate(v) for k, v in values.items()}
        noise.append({"epsilon": epsilon, "source": source,
                      **{k + "_mean": float(v.mean()) for k, v in merged.items()},
                      "linf_max": float(merged["linf"].max())})
    for kind, e in example_candidates.items():
        for k in ("clean", "adversarial", "delta"):
            arrays[f"example_{kind}_{k}"] = e.pop(k)
    np.savez_compressed(args.output / "per_image.npz", **arrays)
    output = {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": perf_counter() - started,
        "common_clean_correct_count": len(ids), "common_clean_index_sha256_int64le": index_sha,
        "clean_correct_counts": {k: int(v.sum()) for k, v in correct.items()},
        "dataset_sha256": {p.name: sha(p) for p in (args.data / "MNIST/raw").glob("t10k-*-ubyte")},
        "protocol_sha256": sha(args.output / "run_protocol.json"),
        "per_image_sha256": sha(args.output / "per_image.npz"),
        "rows": rows, "perturbation_summary": noise, "examples": example_candidates,
        "prior_transfer_provenance_verified": True,
        "all_parameters_frozen_and_without_grad": all(not p.requires_grad and p.grad is None for m in models.values() for p in m.parameters()),
    }
    assert output["all_parameters_frozen_and_without_grad"]
    dump(args.output / "summary.json", output)
    print(f"Saved {len(rows)} rows to {args.output} ({output['runtime_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

# This project was completed with assistance from OpenAI Codex.
