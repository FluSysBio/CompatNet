#!/usr/bin/env python3
"""Train and evaluate CompatNet."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import sys
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from censored_utils import (
    REG_LOSSES, balanced_subset, create_loaders, embedding_dim, evaluate,
    load_npz, make_reg_loss, score_arrays, stratified_split, train_epoch,
    val_objective,
)
from config import Config
from model import ACE2RBDBindingModel, CompatNet
from training import CombinedLoss, SAM, get_cosine_schedule_with_warmup
from uncertainty import across_run_uncertainty, bootstrap_ci, fit_temperature
from utils import EarlyStopping, format_time, get_device, set_seed, setup_logger

CLASS_NAMES = {
    3: ["strong", "moderate", "weak"],
    4: ["strong", "medium", "weak", "no_bind"],
}

SCALAR_KEYS = [
    "r2", "mae", "rmse",
    "r2_obs", "rmse_obs", "mae_obs",
    "r2_all_naive", "rmse_censored_aware", "mae_censored_aware",
    "censored_concordance", "censored_mean_overshoot",
    "c_index", "n_comparable", "interval_mae", "interval_rmse",
    "interval_coverage", "tobit_loglik_mean",
    "accuracy", "f1_weighted", "f1_macro",
    "precision_weighted", "precision_macro",
    "recall_weighted", "recall_macro",
    "exact_accuracy", "adjacent_accuracy", "severe_error_rate",
    "ordinal_mae", "quadratic_weighted_kappa", "mcc_multiclass",
    "frac_errors_near_boundary",
    "ece", "ece_adaptive", "mce", "brier", "nll_cls",
    "entropy_normalized", "confidence_mean", "overconfidence",
    "aurc", "eaurc", "selective_acc@70", "selective_acc@90",
    "sigma_residual", "sigma_calibration_ratio", "z_mean", "z_std",
    "picp_68", "picp_95", "crps", "crps_obs", "crps_censored",
    "censored_coverage", "gaussian_nll_obs",
]

HEADLINE = ["r2_obs", "r2", "rmse_obs", "c_index", "interval_mae",
            "accuracy", "f1_macro", "adjacent_accuracy", "ece", "crps"]


def train_one_run(data, cfg, args, train_idx, val_idx, test_idx,
                  device, logger, seed) -> Dict:
    """One training run on one (train, val, test) split."""
    n_cls = data["num_classes"]
    names = CLASS_NAMES.get(n_cls, [str(i) for i in range(n_cls)])
    tc = cfg.training

    set_seed(seed)

    bal = balanced_subset(train_idx, data["class_ids"], seed) if tc.use_two_stage else None
    loaders = create_loaders(data, train_idx, val_idx, test_idx,
                             batch_size=tc.batch_size,
                             eval_batch_size=tc.eval_batch_size,
                             balanced_idx=bal)

    cls_counts = [max(1, int((data["class_ids"][train_idx] == i).sum()))
                  for i in range(n_cls)]
    cw = tc.class_weights if (tc.class_weights and len(tc.class_weights) == n_cls) else None
    cls_loss_fn = CombinedLoss(cls_counts=cls_counts,
                               use_focal=tc.use_focal_loss,
                               use_ldam=tc.use_ldam,
                               class_weights=cw,
                               focal_gamma=tc.focal_gamma,
                               ldam_max_m=tc.ldam_max_m,
                               ldam_s=tc.ldam_s)

    reg_loss_fn, reg_mod = make_reg_loss(args.reg_loss, sigma=args.sigma,
                                         ceiling_pkd=data.get("ceiling_pkd"))
    if reg_mod is not None:
        reg_mod.to(device)

    variant = getattr(args, "variant", "full")
    model = CompatNet(
        embedding_dim=embedding_dim(data),
        num_classes=n_cls,
        dropout=cfg.model.dropout,
        drop_path=cfg.model.drop_path,
        num_heads=cfg.model.num_attention_heads,
        variant=variant,
    ).to(device)

    # Optimize learnable loss parameters with the model.
    _extra_params = [p for p in (reg_mod.parameters() if reg_mod is not None else [])
                     if p.requires_grad]
    _all_params = list(model.parameters()) + _extra_params
    if _extra_params:
        print(f"  optimising {len(_extra_params)} extra loss parameter tensor(s) "
              f"from {type(reg_mod).__name__}")
    if getattr(args, "no_sam", False):
        optimizer = torch.optim.AdamW(_all_params, lr=tc.learning_rate,
                                      weight_decay=tc.weight_decay)
        base_opt = optimizer
    else:
        optimizer = SAM(_all_params, torch.optim.AdamW, rho=tc.sam_rho,
                        lr=tc.learning_rate, weight_decay=tc.weight_decay)
        base_opt = optimizer.base_optimizer

    class_probs = None
    if tc.class_balanced_mixup:
        class_probs = 1.0 / np.asarray(cls_counts, float)
        class_probs /= class_probs.sum()

    eval_kw = dict(ceiling_pkd=data.get("ceiling_pkd"), sigma=args.sigma,
                   class_names=names)

    best_state, best_obj, best_val, history = None, float("inf"), None, []
    epoch_log: list = []

    @torch.no_grad()
    def eval_loss(m, ld):
        """Mean combined loss on a loader, without mixup and without gradients."""
        m.eval()
        tot, nb = 0.0, 0
        for batch in ld:
            rbd, ace2, rm, am, pkd, cid, cen, *_x = [b.to(device) for b in batch]
            p, lg = m(rbd, ace2, rm, am)
            lr_ = (reg_loss_fn(p, pkd, cen, *_x)
                   if _x and getattr(reg_loss_fn, "wants_extra", False)
                   else reg_loss_fn(p, pkd, cen))
            lc_ = cls_loss_fn(lg, cid)
            tot += float(tc.regression_weight * lr_ + tc.classification_weight * lc_)
            nb += 1
        return tot / max(nb, 1)

    def _loop(stage: int, loader, n_epochs: int, every: int, patience: int):
        nonlocal best_state, best_obj, best_val
        steps = max(1, n_epochs * len(loader) // tc.grad_accumulation)
        warm = max(1, tc.warmup_epochs * len(loader) // tc.grad_accumulation)
        sched = get_cosine_schedule_with_warmup(base_opt, warm, steps, tc.min_lr_ratio)
        stopper = EarlyStopping(patience=max(3, patience // every), min_delta=1e-6)

        for ep in range(1, n_epochs + 1):
            tm = train_epoch(model, loader, optimizer, sched, cls_loss_fn,
                             reg_loss_fn, device, tc.grad_accumulation,
                             tc.regression_weight, tc.classification_weight,
                             tc.use_mixup, tc.mixup_alpha, class_probs,
                             tc.max_grad_norm)
            if getattr(args, "log_every_epoch", False):
                row = {"stage": stage, "epoch": ep,
                       "train_loss": round(tm["loss"], 6),
                       "train_reg_loss": round(tm["reg_loss"], 6),
                       "train_cls_loss": round(tm["cls_loss"], 6)}
                for name, ld in (("train", loaders["train"]), ("val", loaders["val"]),
                                 ("test", loaders["test"])):
                    row[f"{name}_loss"] = round(eval_loss(model, ld), 6)
                    mm = evaluate(model, ld, device, level="cheap", **eval_kw)
                    for k in ("accuracy", "f1_macro", "r2", "mae"):
                        if k in mm:
                            row[f"{name}_{k}"] = round(float(mm[k]), 6)
                epoch_log.append(row)

            if ep % every == 0 or ep == 1:
                vm = evaluate(model, loaders["val"], device,
                              level="standard", **eval_kw)
                obj = val_objective(vm)
                history.append({
                    "stage": stage, "epoch": ep,
                    "train_loss": round(tm["loss"], 6),
                    "train_reg_loss": round(tm["reg_loss"], 6),
                    "train_cls_loss": round(tm["cls_loss"], 6),
                    "val_obj": round(obj, 6),
                    **{f"val_{k}": round(float(vm[k]), 4)
                       for k in ("r2", "r2_obs", "rmse", "mae", "accuracy",
                                 "f1_macro", "f1_weighted", "adjacent_accuracy")
                       if k in vm},
                })
                logger.info(f"  [S{stage}] ep {ep:3d} loss {tm['loss']:.4f} "
                            f"val R2_obs {vm.get('r2_obs', float('nan')):.4f} "
                            f"acc {vm['accuracy']:.4f} "
                            f"F1m {vm['f1_macro']:.4f}")
                if obj < best_obj - 1e-6:
                    best_obj, best_val = obj, vm
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                if stopper(obj):
                    logger.info(f"  early stop at epoch {ep}")
                    break

    if tc.use_two_stage and "balanced" in loaders:
        _loop(1, loaders["balanced"],
              getattr(args, "stage1_epochs", None) or tc.stage1_epochs,
              10, tc.patience // 2)
        if best_state is not None:
            model.load_state_dict(best_state)
        best_obj = float("inf")

    _loop(2, loaders["train"],
          getattr(args, "epochs", None) or (tc.stage2_epochs if tc.use_two_stage
                                            else tc.epochs),
          15, tc.patience)

    if best_state is not None:
        model.load_state_dict(best_state)

    train_m = evaluate(model, loaders["train"], device, level="standard",
                       **eval_kw)
    val_m, val_out = evaluate(model, loaders["val"], device, level="full",
                              return_outputs=True, **eval_kw)

    # Fit temperature on validation logits only.
    temperature = 1.0
    if getattr(args, "temperature_scaling", True):
        try:
            temperature = fit_temperature(val_out["logits"], val_out["cls_true"])
        except Exception as e:
            logger.warning(f"  temperature fit failed ({e}); using T=1")
            temperature = 1.0

    test_m, test_out, test_extras = evaluate(
        model, loaders["test"], device, level="full", return_outputs=True,
        return_extras=True, **eval_kw)

    test_m_T, _ = score_arrays(
        test_out["pkd_true"], test_out["pkd_pred"], test_out["logits"],
        test_out["cls_true"], test_out["censored"],
        ceiling_pkd=data.get("ceiling_pkd"), sigma=args.sigma,
        class_names=names, temperature=temperature, level="full")
    test_m["temperature_fitted"] = float(temperature)
    for k in ("ece", "ece_adaptive", "mce", "brier", "nll_cls",
              "entropy_normalized", "confidence_mean", "overconfidence"):
        if k in test_m_T:
            test_m[f"{k}_tempscaled"] = float(test_m_T[k])

    return {
        "state_dict": best_state,
        "model_config": model.get_config(),
        "train_metrics": train_m,
        "val_metrics": val_m,
        "test_metrics": test_m,
        "test_outputs": test_out,
        "test_extras": test_extras,
        "test_idx": np.asarray(test_idx),
        "temperature": float(temperature),
        "fitted_sigmas": (reg_mod.sigmas().tolist()
                          if hasattr(reg_mod, "sigmas") else None),
        "history": history,
        "epoch_log": epoch_log,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "cls_counts_train": cls_counts,
    }



def _sample_ids(data, idx) -> List[str]:
    sids = data.get("sample_ids")
    return [str(sids[i]) if sids is not None else str(int(i)) for i in idx]


def prediction_rows(data, res, names, fold, seed) -> List[Dict]:
    """One row per held-out pair. Carries the per-sample uncertainty columns as well as the point predictions, so the reliability diagram, the selective."""
    o, idx = res["test_outputs"], res["test_idx"]
    sids = _sample_ids(data, idx)
    p = np.clip(o["proba"], 1e-12, 1.0)
    ent = -(p * np.log(p)).sum(1)
    rows = []
    for k in range(len(idx)):
        pt, pp = float(o["pkd_true"][k]), float(o["pkd_pred"][k])
        ct, cp = int(o["cls_true"][k]), int(o["cls_pred"][k])
        row = {
            "fold": fold, "seed": seed, "sample_id": sids[k],
            "pkd_true": round(pt, 6), "pkd_pred": round(pp, 6),
            "kd_true_nM": round(10 ** (9 - pt), 4),
            "kd_pred_nM": round(10 ** (9 - pp), 4),
            "censored": int(bool(o["censored"][k])),
            "residual": round(pp - pt, 6),
            "class_true": names[ct], "class_pred": names[cp],
            "correct": int(ct == cp),
            "ordinal_distance": abs(ct - cp),
            "confidence": round(float(p[k].max()), 6),
            "entropy": round(float(ent[k]), 6),
        }
        for j, nm in enumerate(names):
            row[f"p_{nm}"] = round(float(p[k, j]), 6)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def censoring_sensitivity(metrics: Dict, n_censored: int, n_total: int) -> Dict:
    """The same held-out predictions scored three ways, so the effect of the censoring assumption is a number rather than a claim."""
    r2 = metrics.get("r2")
    r2_obs = metrics.get("r2_obs")
    conc = metrics.get("censored_concordance")
    out = {
        "n_total": int(n_total),
        "n_censored": int(n_censored),
        "frac_censored": round(n_censored / max(n_total, 1), 4),
        "naive": {k: metrics.get(k) for k in ("r2", "rmse", "mae")},
        "observed_only": {k: metrics.get(k) for k in
                          ("r2_obs", "rmse_obs", "mae_obs")},
        "censored_aware": {k: metrics.get(k) for k in
                           ("rmse_censored_aware", "mae_censored_aware",
                            "censored_concordance", "censored_mean_overshoot")},
        "interval_based": {k: metrics.get(k) for k in
                           ("interval_mae", "interval_rmse",
                            "interval_coverage")},
        "ceiling_free": {k: metrics.get(k) for k in
                         ("c_index", "n_comparable", "tobit_loglik_mean")},
    }
    if r2 is not None and r2_obs is not None:
        out["r2_naive_minus_r2_observed"] = round(float(r2) - float(r2_obs), 4)
    if conc is not None:
        out["frac_nondetects_above_own_limit"] = round(1.0 - float(conc), 4)
    out["conclusion_changed"] = bool(
        (r2 is not None and r2_obs is not None
         and float(r2) >= 0.7 and float(r2_obs) < 0.5)
        or (conc is not None and float(conc) < 0.8))
    out["note"] = (
        "Do not compare naive r2 across different assumed ceilings: raising "
        "the ceiling moves every censored target and changes var(y), so the "
        "denominator differs between runs. Compare c_index, interval_mae, "
        "r2_obs and the classification metrics instead.")
    return out


def main():
    ap = argparse.ArgumentParser(description="Train CompatNet, censoring-aware")
    ap.add_argument("--data", required=True, help="preprocessed .npz")
    ap.add_argument("--config", default=None, help="config YAML")
    ap.add_argument("--out", default="outputs/run", help="output directory")
    ap.add_argument("--reg-loss", default="focal_mse", choices=list(REG_LOSSES),
                    help="regression loss; 'tobit' enables censored regression")
    ap.add_argument("--sigma", type=float, default=0.35,
                    help="pKd measurement SD for the Tobit likelihood")
    ap.add_argument("--folds", type=int, default=None,
                    help="outer CV folds (default: config, 3)")
    ap.add_argument("--seeds", type=int, default=None,
                    help="seeds per fold (default: config, 3)")
    ap.add_argument("--epochs", type=int, default=None, help="stage 2 epochs")
    ap.add_argument("--stage1-epochs", type=int, default=None)
    ap.add_argument("--no-two-stage", action="store_true")
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--no-temperature-scaling", action="store_true",
                    help="skip the validation-fitted temperature")
    ap.add_argument("--bootstrap", type=int, default=5000,
                    help="bootstrap resamples for the CI on each mean")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None, help="label stored in summary.json")
    ap.add_argument("--variant", default="full", choices=list(CompatNet.VARIANTS),
                    help="component ablation; 'full' is the complete model")
    ap.add_argument("--only-fold", type=int, default=None,
                    help="train only this fold (1-indexed) of the --folds split. "
                         "Note --folds 1 is coerced to 2 upstream, so use e.g. "
                         "--folds 5 --only-fold 1 for a single 80/20 split.")
    ap.add_argument("--log-every-epoch", action="store_true",
                    help="log train/val/test loss and metrics every epoch (adds compute)")
    args = ap.parse_args()
    args.temperature_scaling = not args.no_temperature_scaling

    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.folds:
        cfg.training.num_folds = args.folds
    if args.seeds:
        cfg.training.num_seeds = args.seeds
    if args.no_two_stage:
        cfg.training.use_two_stage = False

    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)
    res_dir = out / "results"
    logger = setup_logger("training", log_file=str(out / "training.log"))
    device = get_device(cfg.device)

    logger.info("=" * 78)
    logger.info(f"CompatNet training | reg_loss={args.reg_loss} | "
                f"sigma={args.sigma} | device={device}")
    logger.info("=" * 78)

    data = load_npz(args.data)
    n_cls = data["num_classes"]
    names = CLASS_NAMES.get(n_cls, [str(i) for i in range(n_cls)])
    logger.info(f"label scheme: {n_cls} classes {names}")
    if args.reg_loss.startswith("tobit") and not data["censored"].any():
        raise SystemExit("--reg-loss tobit but no censored samples in the data.")

    norm = {k: data[k].tolist() for k in
            ("norm_rbd_mean", "norm_rbd_std", "norm_ace2_mean", "norm_ace2_std")
            if k in data}
    if not norm:
        logger.info("WARNING: no normalisation stats in the npz; inference "
                    "will have to recompute them.")

    y = data["class_ids"]
    n = len(y)
    n_folds = max(2, cfg.training.num_folds)
    n_seeds = max(1, cfg.training.num_seeds)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=args.seed)
    folds = [te for _, te in skf.split(np.arange(n), y)]

    logger.info(f"protocol: {n_folds}-fold stratified CV x {n_seeds} seeds "
                f"= {n_folds * n_seeds} runs; every pair is held out "
                f"{n_seeds} times, which is what the epistemic spread is "
                f"computed over")

    runs: List[Dict] = []
    history_rows: List[Dict] = []
    pred_rows: List[Dict] = []
    per_class_rows: List[Dict] = []
    cutoff_rows: List[Dict] = []
    band_rows: List[Dict] = []
    pooled_src = {"ids": [], "pkd_pred": [], "proba": [], "cls_true": [],
                  "pkd_true": [], "logits": [], "censored": []}
    best_obj_overall, best_tag = float("inf"), None
    t_all = time.time()
    total = len(folds) * n_seeds
    k = 0

    if args.only_fold is not None:
        if not 1 <= args.only_fold <= len(folds):
            sys.exit(f"--only-fold must be between 1 and {len(folds)}")
        _keep = args.only_fold - 1
        logger.info(f"--only-fold {args.only_fold}: training fold {args.only_fold} of "
                    f"{len(folds)} only ({len(folds[_keep])} test pairs, "
                    f"{n - len(folds[_keep])} train+val). The other "
                    f"{n - len(folds[_keep])} pairs get NO held-out prediction, so "
                    f"pooled metrics cover the test fold alone.")
        folds = [folds[_keep]]

    for fi, test_idx in enumerate(folds):
        trval = np.setdiff1d(np.arange(n), test_idx)
        for si in range(n_seeds):
            k += 1
            seed = args.seed + si
            tr, va = stratified_split(trval, y, 0.111, seed)
            logger.info(f"\n{'-'*70}\nRUN {k}/{total} | fold {fi+1} | seed {seed} | "
                        f"train {len(tr)} val {len(va)} test {len(test_idx)}")

            t0 = time.time()
            res = train_one_run(data, cfg, args, tr, va, test_idx,
                                device, logger, seed)
            if res.get("epoch_log"):
                write_csv(res_dir / f"epoch_curve_fold{fi+1}_seed{seed}.csv",
                          res["epoch_log"])
            dt = time.time() - t0
            if k == 1:
                logger.info(f"  params: {res['n_params']:,}")

            tm = res["test_metrics"]
            logger.info(
                f"  done in {format_time(dt)} | "
                f"test R2_obs {tm.get('r2_obs', float('nan')):.4f} "
                f"R2_naive {tm['r2']:.4f} acc {tm['accuracy']:.4f} "
                f"F1m {tm['f1_macro']:.4f} C-idx {tm.get('c_index', float('nan')):.4f} "
                f"ECE {tm.get('ece', float('nan')):.4f} T {res['temperature']:.3f}")

            ck = {
                "state_dict": res["state_dict"],
                "model_config": res["model_config"],
                "num_classes": n_cls,
                "class_names": names,
                "reg_loss": args.reg_loss,
                "sigma": args.sigma,
                "fitted_sigmas": res.get("fitted_sigmas"),
                "platform_names": [str(x) for x in data.get("platform_names", [])],
                "temperature": res["temperature"],
                "ceiling_pkd": data.get("ceiling_pkd"),
                "censoring_limits_nM": data.get("censoring_limits_nM", []),
                "normalization_stats": norm,
                "fold": fi, "seed": seed,
                "num_folds": n_folds,
                "cv_seed": args.seed,
                "val_metrics": {kk: vv for kk, vv in res["val_metrics"].items()
                                if kk not in ("per_class", "confusion_matrix")},
                "test_metrics": {kk: vv for kk, vv in tm.items()
                                 if kk not in ("per_class", "confusion_matrix")},
            }
            fname = f"model_fold{fi+1}_seed{seed}.pt"
            torch.save(ck, out / "models" / fname)

            obj = val_objective(res["val_metrics"])
            if obj < best_obj_overall:
                best_obj_overall = obj
                best_tag = {"fold": fi, "seed": seed, "file": fname,
                            "val_objective": round(float(obj), 6),
                            "temperature": res["temperature"]}
                torch.save(ck, out / "models" / "best_model.pt")
                logger.info(f"  new best (val objective {obj:.4f})")

            rows = prediction_rows(data, res, names, fi + 1, seed)
            write_csv(res_dir / f"predictions_fold{fi+1}_seed{seed}.csv", rows)
            pred_rows.extend(rows)

            for nm, d in tm.get("per_class", {}).items():
                per_class_rows.append({
                    "scope": f"fold{fi+1}_seed{seed}", "fold": fi + 1,
                    "seed": seed, "class": nm,
                    "precision": round(d["precision"], 4),
                    "recall": round(d["recall"], 4),
                    "f1": round(d["f1"], 4),
                    "support": d["support"]})
            for r in res["test_extras"].get("cutoff_table", []):
                cutoff_rows.append({"scope": f"fold{fi+1}_seed{seed}",
                                    "fold": fi + 1, "seed": seed, **r})
            for r in res["test_extras"].get("boundary_bands", []):
                band_rows.append({"scope": f"fold{fi+1}_seed{seed}",
                                  "fold": fi + 1, "seed": seed, **r})

            o = res["test_outputs"]
            pooled_src["ids"].append(_sample_ids(data, res["test_idx"]))
            pooled_src["pkd_pred"].append(o["pkd_pred"])
            pooled_src["pkd_true"].append(o["pkd_true"])
            pooled_src["proba"].append(o["proba"])
            pooled_src["logits"].append(o["logits"])
            pooled_src["cls_true"].append(o["cls_true"])
            pooled_src["censored"].append(o["censored"])

            for h in res["history"]:
                h.update(fold=fi + 1, seed=seed, run=k)
            history_rows.extend(res["history"])

            runs.append({
                "run": k, "fold": fi + 1, "seed": seed,
                "train_time_seconds": round(dt, 1),
                "n_params": res["n_params"],
                "n_train": int(len(tr)), "n_val": int(len(va)),
                "n_test": int(len(test_idx)),
                "cls_counts_train": res["cls_counts_train"],
                "temperature": res["temperature"],
                "val": res["val_metrics"],
                "test": tm,
            })

    def _stat(split, key):
        v = [r[split][key] for r in runs
             if isinstance(r[split].get(key), (int, float))
             and np.isfinite(r[split][key])]
        if not v:
            return None
        ci = bootstrap_ci(v, n_boot=args.bootstrap, seed=args.seed)
        return {"mean": round(float(np.mean(v)), 4),
                "std": round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 4),
                "min": round(float(np.min(v)), 4),
                "max": round(float(np.max(v)), 4),
                "ci95_lo": round(ci.get("lo", float("nan")), 4),
                "ci95_hi": round(ci.get("hi", float("nan")), 4),
                "n": len(v)}

    cv = {f"{s}_{kk}": _stat(s, kk) for s in ("val", "test") for kk in SCALAR_KEYS}
    cv = {kk: vv for kk, vv in cv.items() if vv is not None}

    cm = np.zeros((n_cls, n_cls), int)
    for r in runs:
        cm += np.asarray(r["test"]["confusion_matrix"], int)

    # Report both fold averages and pooled metrics.
    cat = {k: np.concatenate(v) for k, v in pooled_src.items() if k != "ids"}
    pooled_m, pooled_extras = score_arrays(
        cat["pkd_true"], cat["pkd_pred"], cat["logits"], cat["cls_true"],
        cat["censored"], ceiling_pkd=data.get("ceiling_pkd"),
        sigma=args.sigma, class_names=names, level="full")

    for nm, d in pooled_m.get("per_class", {}).items():
        per_class_rows.append({"scope": "pooled", "fold": "", "seed": "",
                               "class": nm,
                               "precision": round(d["precision"], 4),
                               "recall": round(d["recall"], 4),
                               "f1": round(d["f1"], 4),
                               "support": d["support"]})
    for r in pooled_extras.get("cutoff_table", []):
        cutoff_rows.append({"scope": "pooled", "fold": "", "seed": "", **r})
    for r in pooled_extras.get("boundary_bands", []):
        band_rows.append({"scope": "pooled", "fold": "", "seed": "", **r})

    write_csv(res_dir / "per_class_metrics.csv", per_class_rows)
    write_csv(res_dir / "cutoff_metrics.csv", cutoff_rows)
    write_csv(res_dir / "boundary_bands.csv", band_rows)
    write_csv(res_dir / "predictions_all.csv", pred_rows)
    write_csv(res_dir / "reliability_bins.csv",
              [{"scheme": "uniform", **r}
               for r in pooled_extras.get("reliability_bins", [])]
              + [{"scheme": "quantile", **r}
                 for r in pooled_extras.get("reliability_bins_adaptive", [])])

    epi = across_run_uncertainty(pooled_src["ids"], pooled_src["pkd_pred"],
                                 pooled_src["proba"], pooled_src["cls_true"])
    unc = {
        "note": ("Calibration is reported on the pooled held-out predictions. "
                 "Temperatures are fitted on each run's validation fold only "
                 "and applied to its test fold, never fitted on test."),
        "temperatures_per_run": [r["temperature"] for r in runs],
        "temperature_mean": round(float(np.mean([r["temperature"] for r in runs])), 4),
        "classification_calibration_pooled": {
            kk: pooled_m[kk] for kk in
            ("ece", "ece_adaptive", "mce", "brier", "nll_cls",
             "entropy_mean", "entropy_normalized", "confidence_mean",
             "overconfidence", "aurc", "eaurc")
            if kk in pooled_m},
        "selective_prediction_pooled": {
            kk: vv for kk, vv in pooled_m.items()
            if kk.startswith("selective_acc@")},
        "classification_calibration_per_run_tempscaled": {
            kk: _stat("test", kk) for kk in
            ("ece_tempscaled", "brier_tempscaled", "nll_cls_tempscaled")
            if any("ece_tempscaled" in r["test"] for r in runs)},
        "regression_calibration_pooled": {
            kk: pooled_m[kk] for kk in
            ("sigma_assumed", "sigma_residual", "sigma_calibration_ratio",
             "sigma_calibrated", "z_mean", "z_std", "picp_68", "picp_95",
             "mpiw_95", "crps", "crps_obs", "crps_censored",
             "censored_coverage", "gaussian_nll_obs")
            if kk in pooled_m},
        "epistemic_across_seeds": epi,
        "reading": (
            "sigma_calibration_ratio is residual SD divided by the assumed "
            "sigma. A ratio well above 1 means the Tobit sigma and every "
            "predictive interval are too narrow, and the honest statement is "
            "that the gap is model error rather than assay error. "
            "epistemic_pkd_std is the spread of the prediction for the same "
            "pair across the seeds that held it out; with a dataset this size "
            "it is expected to be non-trivial and should be reported next to "
            "the point estimate."),
    }
    with open(res_dir / "uncertainty.json", "w", encoding="utf-8") as f:
        json.dump(unc, f, indent=2, default=float)

    sens = {
        "pooled": censoring_sensitivity(pooled_m, int(cat["censored"].sum()),
                                        int(cat["censored"].size)),
        "across_runs": {kk: cv.get(f"test_{kk}") for kk in
                        ("r2", "r2_obs", "rmse_obs", "c_index",
                         "interval_mae", "interval_coverage",
                         "censored_concordance", "tobit_loglik_mean")},
        "reg_loss": args.reg_loss,
        "sigma": args.sigma,
        "how_to_use": (
            "Run this script twice on the same npz, once with "
            "--reg-loss focal_mse and once with --reg-loss tobit, then "
            "compare the two output directories fold by fold."),
    }
    with open(res_dir / "censoring_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(sens, f, indent=2, default=float)

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tag": args.tag or f"{n_cls}class_{args.reg_loss}",
        "data": str(args.data),
        "num_classes": n_cls,
        "class_names": names,
        "reg_loss": args.reg_loss,
        "sigma": args.sigma,
        "ceiling_pkd": data.get("ceiling_pkd"),
        "censoring_limits_nM": data.get("censoring_limits_nM", []),
        "n_samples": int(n),
        "n_censored": int(data["censored"].sum()),
        "num_folds": len(folds),
        "num_seeds": n_seeds,
        "total_runs": len(runs),
        "total_time_seconds": round(time.time() - t_all, 1),
        "best_model": best_tag,
        "cv_statistics": cv,
        "pooled_test_metrics": {kk: vv for kk, vv in pooled_m.items()
                                if kk not in ("per_class", "confusion_matrix")},
        "pooled_per_class": pooled_m.get("per_class", {}),
        "pooled_test_confusion_matrix": cm.tolist(),
        "pooled_cutoff_table": pooled_extras.get("cutoff_table", []),
        "pooled_boundary_bands": pooled_extras.get("boundary_bands", []),
        "epistemic_across_seeds": epi,
        "runs": [{kk: vv for kk, vv in r.items()} for r in runs],
    }
    with open(res_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    with open(res_dir / "run_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, indent=2, default=float)
    with open(res_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(pooled_extras.get("classification_report_text", ""))

    flat = []
    for r in runs:
        row = {"run": r["run"], "fold": r["fold"], "seed": r["seed"],
               "n_train": r["n_train"], "n_test": r["n_test"],
               "n_params": r["n_params"], "temperature": r["temperature"],
               "train_time_seconds": r["train_time_seconds"]}
        for s in ("val", "test"):
            for kk in SCALAR_KEYS:
                if isinstance(r[s].get(kk), (int, float)):
                    row[f"{s}_{kk}"] = round(float(r[s][kk]), 6)
        for kk, vv in r["test"].items():
            if kk.startswith("cut") and isinstance(vv, (int, float)):
                row[f"test_{kk}"] = round(float(vv), 6)
        flat.append(row)
    write_csv(res_dir / "per_run_metrics.csv", flat)

    if history_rows:
        write_csv(res_dir / "train_history.csv", history_rows)

    logger.info("\n" + "=" * 78)
    logger.info(f"COMPLETE in {format_time(time.time() - t_all)}  "
                f"({len(runs)} runs = {len(folds)} folds x {n_seeds} seeds)")
    logger.info(f"{'metric':<22}{'mean':>9}{'SD':>9}{'95% CI':>20}{'pooled':>10}")
    for kk in HEADLINE:
        s = cv.get(f"test_{kk}")
        if not s:
            continue
        pv = pooled_m.get(kk)
        ci = "[%.4f, %.4f]" % (s["ci95_lo"], s["ci95_hi"])
        pv_s = "%.4f" % pv if isinstance(pv, (int, float)) else ""
        logger.info(f"  test {kk:<17}{s['mean']:>9.4f}{s['std']:>9.4f}"
                    f"{ci:>20}{pv_s:>10}")
    logger.info("")
    logger.info("per class, pooled over every held-out prediction")
    for nm, d in pooled_m.get("per_class", {}).items():
        logger.info(f"  {nm:<12} P {d['precision']:.3f}  R {d['recall']:.3f}  "
                    f"F1 {d['f1']:.3f}  n={d['support']}")
    logger.info("")
    logger.info("cutoff errors, pooled")
    for r in pooled_extras.get("cutoff_table", []):
        logger.info(f"  {r['cutoff_nM']:>7.0f} nM  "
                    f"cls MCC {r.get('cls_mcc', float('nan')):.3f}  "
                    f"sens {r.get('cls_sensitivity', float('nan')):.3f}  "
                    f"spec {r.get('cls_specificity', float('nan')):.3f}  "
                    f"reg MCC {r.get('reg_mcc', float('nan')):.3f}  "
                    f"mean crossing {r.get('reg_mean_crossing_distance_pkd', float('nan')):.3f} pKd  "
                    f"indeterminate {r.get('n_indeterminate', 0)}")
    logger.info("")
    logger.info(f"calibration (pooled): ECE {pooled_m.get('ece', float('nan')):.4f}  "
                f"Brier {pooled_m.get('brier', float('nan')):.4f}  "
                f"sigma_resid {pooled_m.get('sigma_residual', float('nan')):.3f} "
                f"vs assumed {args.sigma}  "
                f"PICP95 {pooled_m.get('picp_95', float('nan')):.3f}")
    if epi.get("epistemic_pkd_std") is not None:
        logger.info(f"epistemic spread across seeds: "
                    f"{epi['epistemic_pkd_std']:.3f} pKd mean, "
                    f"{epi.get('epistemic_pkd_std_p90', float('nan')):.3f} at p90, "
                    f"argmax disagreement {epi.get('argmax_disagreement', float('nan')):.3f}")
    logger.info(f"\nwrote {res_dir}/summary.json and 10 companion files")
    logger.info("=" * 78)


if __name__ == "__main__":
    main()
