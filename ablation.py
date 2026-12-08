#!/usr/bin/env python3
"""Run component and training ablations for CompatNet."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import torch
from sklearn.model_selection import RepeatedStratifiedKFold

from censored_utils import load_npz, stratified_split
from config import Config
from model import ACE2RBDBindingModel, CompatNet
from train_final import prediction_rows, train_one_run, write_csv

CLASS_NAMES = {3: ["strong", "moderate", "weak"],
               4: ["strong", "medium", "weak", "no_bind"]}

REPORT_METRICS = ("r2_obs", "f1_macro", "accuracy", "c_index", "mae_obs")

COMPONENTS: Dict[str, Dict] = {
    "full": dict(variant="full", ov={}, axis="reference",
                 desc="Full CompatNet"),
    "no_lora": dict(variant="full", ov={}, axis="domain_adaptation",
                    desc="w/o LoRA adaptation (stock ESM-2 embeddings)",
                    needs_base=True),
    "no_gate": dict(variant="no_gate", ov={}, axis="cross_attention",
                    desc="w/o gated cross-attention"),
    "no_refine": dict(variant="no_refine", ov={}, axis="refinement",
                      desc="w/o local global refinement"),
    "no_global": dict(variant="no_global", ov={}, axis="refinement",
                      desc="w/o global attention"),
    "no_local": dict(variant="no_local", ov={}, axis="refinement",
                     desc="refinement keeps global attention only"),
    "concat_mlp": dict(variant="concat_mlp", ov={}, axis="cross_attention",
                       desc="no cross-attention, pool then MLP"),
    "xattn_x1": dict(variant="xattn_x1", ov={}, axis="cross_attention",
                     desc="one cross-attention block instead of three"),
}

COMPONENT_FIGURE = ["full", "no_lora", "no_gate", "no_refine", "no_global"]

TRAINING: Dict[str, Dict] = {
    "full": dict(variant="full", ov={}, axis="reference",
                 desc="full training strategy"),

    "reg_only": dict(variant="reg_only", ov={}, axis="multitask",
                     desc="regression head only"),
    "cls_only": dict(variant="cls_only", ov={}, axis="multitask",
                     desc="classification head only"),

    "mse_reg": dict(variant="full", ov={"reg_loss": "mse"}, axis="loss",
                    desc="plain MSE instead of focal MSE"),
    "huber_reg": dict(variant="full", ov={"reg_loss": "huber"}, axis="loss",
                      desc="Huber instead of focal MSE"),
    "focal_mse_reg": dict(variant="full", ov={"reg_loss": "focal_mse"}, axis="loss",
                          desc="focal MSE, censoring ignored"),
    "tobit_reg": dict(variant="full", ov={"reg_loss": "tobit"}, axis="loss",
                      desc="censored (Tobit) regression"),
    "no_focal_cls": dict(variant="full", ov={"use_focal_loss": False}, axis="loss",
                         desc="classification focal term removed"),
    "no_ldam": dict(variant="full", ov={"use_ldam": False}, axis="loss",
                    desc="LDAM margin term removed"),
    "no_class_weights": dict(variant="full", ov={"class_weights": None}, axis="loss",
                             desc="uniform class weights"),
    "plain_ce": dict(variant="full",
                     ov={"use_focal_loss": False, "use_ldam": False,
                         "class_weights": None},
                     axis="loss", desc="plain cross-entropy"),

    "no_mixup": dict(variant="full", ov={"use_mixup": False}, axis="optimization",
                     desc="mixup augmentation removed"),
    "no_sam": dict(variant="full", ov={"use_sam": False}, axis="optimization",
                   desc="AdamW instead of SAM"),
    "no_two_stage": dict(variant="full", ov={"use_two_stage": False},
                         axis="optimization", desc="single-stage training"),
}

SUITES = {"components": COMPONENTS, "training": TRAINING}


def get_logger(path: Path) -> logging.Logger:
    lg = logging.getLogger("ablation")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def build_arm(cfg: Config, spec: Dict, args) -> "tuple[Config, SimpleNamespace]":
    """Apply an arm's overrides to a copy of the config and the trainer args."""
    c = copy.deepcopy(cfg)
    ov = dict(spec["ov"])

    reg_loss = ov.pop("reg_loss", args.reg_loss)
    use_sam = ov.pop("use_sam", True)
    for key, val in ov.items():
        if not hasattr(c.training, key):
            raise KeyError(f"TrainingConfig has no field {key!r}")
        setattr(c.training, key, val)

    targs = SimpleNamespace(
        reg_loss=reg_loss,
        sigma=args.sigma,
        variant=spec["variant"],
        no_sam=(not use_sam),
        epochs=args.epochs,
        stage1_epochs=args.stage1_epochs,
        temperature_scaling=True,
        log_every_epoch=False,
    )
    return c, targs


def check_equivalence(data, cfg, device) -> bool:
    """CompatNet(variant='full') must equal ACE2RBDBindingModel, bit for bit."""
    from censored_utils import embedding_dim, seq_len

    D = int(embedding_dim(data))
    kw = dict(embedding_dim=D, num_classes=data["num_classes"],
              dropout=cfg.model.dropout, drop_path=cfg.model.drop_path,
              num_heads=cfg.model.num_attention_heads)
    torch.manual_seed(0)
    orig = ACE2RBDBindingModel(**kw).eval()
    torch.manual_seed(0)
    abl = CompatNet(variant="full", **kw).eval()
    info = abl.load_state_dict(orig.state_dict(), strict=True)

    b = 2
    x1 = torch.randn(b, min(30, seq_len(data, "rbd")), D)
    x2 = torch.randn(b, min(40, seq_len(data, "ace2")), D)
    m1 = torch.ones(b, x1.shape[1], dtype=torch.bool)
    m2 = torch.ones(b, x2.shape[1], dtype=torch.bool)
    with torch.no_grad():
        po, co = orig(x1, x2, m1, m2)
        pa, ca = abl(x1, x2, m1, m2)
    dp, dc = float((po - pa).abs().max()), float((co - ca).abs().max())

    print("Equivalence check")
    print(f"  strict checkpoint load    : {info}")
    print(f"  identical parameter count : "
          f"{sum(p.numel() for p in orig.parameters()) == sum(p.numel() for p in abl.parameters())}")
    print(f"  state_dict keys           : {len(orig.state_dict())} vs {len(abl.state_dict())}")
    print(f"  max |pKd difference|      : {dp:.3e}")
    print(f"  max |logit difference|    : {dc:.3e}")
    ok = dp == 0.0 and dc == 0.0
    print(f"  RESULT                    : {'PASS' if ok else 'FAIL'}")
    return ok


def analyze(rows: List[Dict], arms: Dict[str, Dict]) -> Dict:
    """Fold-paired comparison of every arm against the reference arm."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    ref = {(r["fold"], r["seed"]): r for r in rows if r["arm"] == "full"}
    summary: Dict[str, Dict] = {}

    for arm in dict.fromkeys(r["arm"] for r in rows):
        sel = [r for r in rows if r["arm"] == arm]
        spec = arms.get(arm, {})
        block = {"_axis": spec.get("axis", ""), "_desc": spec.get("desc", ""),
                 "_n_runs": len(sel)}
        for m in REPORT_METRICS:
            vals = [r[m] for r in sel if r.get(m) is not None and np.isfinite(r[m])]
            if not vals:
                continue
            block[m] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))
                        if len(vals) > 1 else 0.0, "n": len(vals)}
            if arm == "full":
                continue
            pairs = [(r[m], ref[(r["fold"], r["seed"])][m]) for r in sel
                     if (r["fold"], r["seed"]) in ref
                     and r.get(m) is not None and np.isfinite(r[m])]
            if not pairs:
                continue
            d = np.array([a - b for a, b in pairs], float)
            block[m]["delta_vs_full"] = float(d.mean())
            block[m]["delta_sd"] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
            block[m]["n_pairs"] = len(d)
            if wilcoxon is not None and len(d) >= 5 and np.any(d != 0):
                try:
                    block[m]["wilcoxon_p"] = float(wilcoxon(d).pvalue)
                except ValueError:
                    pass
        summary[arm] = block
    return summary


def write_tables(summary: Dict, out: Path, order: List[str]) -> None:
    for m in REPORT_METRICS:
        rows = []
        for arm in order:
            b = summary.get(arm, {})
            if m not in b:
                continue
            e = b[m]
            rows.append({"arm": arm, "axis": b["_axis"], "description": b["_desc"],
                         "mean": round(e["mean"], 5), "sd": round(e["sd"], 5),
                         "n": e["n"],
                         "delta_vs_full": round(e["delta_vs_full"], 5)
                         if "delta_vs_full" in e else "",
                         "wilcoxon_p": round(e["wilcoxon_p"], 5)
                         if "wilcoxon_p" in e else ""})
        if rows:
            write_csv(out / f"table_{m}.csv", rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="CompatNet component and training ablations")
    ap.add_argument("--suite", default="components", choices=["components", "training", "all"])
    ap.add_argument("--data", required=True, help="preprocessed .npz")
    ap.add_argument("--data-base", default=None,
                    help="second npz from stock ESM-2, for the no_lora arm")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/ablation")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="run only these arms (full is always included)")
    ap.add_argument("--axes", nargs="+", default=None, help="run only these axes")
    ap.add_argument("--figure-only", action="store_true",
                    help="components suite: only the five arms of the default comparison")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--stage1-epochs", type=int, default=None)
    ap.add_argument("--reg-loss", default="focal_mse",
                    help="reference regression loss; an arm may override it")
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--check-equivalence", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config.from_yaml(args.config) if args.config else Config()
    data = load_npz(args.data)
    n_cls = data["num_classes"]
    names = CLASS_NAMES.get(n_cls, [str(i) for i in range(n_cls)])

    # the equivalence check writes nothing, so do it before creating --out
    if args.check_equivalence:
        return 0 if check_equivalence(data, cfg, device) else 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logger = get_logger(out / "ablation.log")

    if args.suite == "all":
        arms = {**COMPONENTS, **TRAINING}
    else:
        arms = dict(SUITES[args.suite])
    if args.figure_only and args.suite == "components":
        arms = {k: v for k, v in arms.items() if k in COMPONENT_FIGURE}
    if args.axes:
        arms = {k: v for k, v in arms.items()
                if v["axis"] in args.axes or k == "full"}
    if args.arms:
        arms = {k: v for k, v in arms.items() if k in args.arms or k == "full"}

    base_data = None
    if any(v.get("needs_base") for v in arms.values()):
        if args.data_base:
            base_data = load_npz(args.data_base)
            if len(base_data["class_ids"]) != len(data["class_ids"]):
                logger.error("--data-base has a different number of pairs; "
                             "it must be the same pairs in the same order")
                return 1
        else:
            dropped = [k for k, v in arms.items() if v.get("needs_base")]
            logger.warning(f"no --data-base given, skipping: {', '.join(dropped)}")
            arms = {k: v for k, v in arms.items() if not v.get("needs_base")}

    # Use identical splits for all arms.
    y = data["class_ids"]
    rskf = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats,
                                   random_state=args.seed)
    splits = []
    for i, (trval, test_idx) in enumerate(rskf.split(np.zeros(len(y)), y)):
        fold = i % args.folds + 1
        seed = args.seed + i // args.folds
        tr, va = stratified_split(trval, y, 0.111, seed)
        splits.append((fold, seed, tr, va, test_idx))

    order = [a for a in arms if a == "full"] + [a for a in arms if a != "full"]
    total = len(order) * len(splits)
    logger.info(f"suite={args.suite} | {len(order)} arms x {len(splits)} runs = {total} trainings")
    for a in order:
        logger.info(f"  {a:<17} [{arms[a]['axis']}] {arms[a]['desc']}")
    if args.dry_run:
        return 0

    rows_path = out / "rows.json"
    rows: List[Dict] = []
    if args.resume and rows_path.exists():
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        logger.info(f"resuming with {len(rows)} runs already done")
    done = {(r["arm"], r["fold"], r["seed"]) for r in rows}

    t0 = time.time()
    for arm in order:
        spec = arms[arm]
        arm_data = base_data if spec.get("needs_base") else data
        for fold, seed, tr, va, te in splits:
            if (arm, fold, seed) in done:
                continue
            c, targs = build_arm(cfg, spec, args)
            logger.info(f"[{len(rows) + 1}/{total}] {arm} fold {fold} seed {seed} "
                        f"| variant={targs.variant} reg_loss={targs.reg_loss}")
            res = train_one_run(arm_data, c, targs, tr, va, te, device, logger, seed)
            m = res["test_metrics"]
            row = {"arm": arm, "axis": spec["axis"], "desc": spec["desc"],
                   "variant": spec["variant"], "reg_loss": targs.reg_loss,
                   "fold": fold, "seed": seed,
                   "n_params": res.get("n_params")}
            for k in REPORT_METRICS:
                v = m.get(k)
                row[k] = float(v) if v is not None and np.isfinite(v) else None
            rows.append(row)
            rows_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

            pdir = out / "predictions" / arm
            pdir.mkdir(parents=True, exist_ok=True)
            write_csv(pdir / f"fold{fold}_seed{seed}.csv",
                      prediction_rows(arm_data, res, names, fold, seed))

    write_csv(out / "rows.csv", rows)
    summary = analyze(rows, arms)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_tables(summary, out, order)

    logger.info(f"\n{len(rows)} runs in {(time.time() - t0) / 60:.1f} min")
    logger.info(f"{'arm':<18}{'r2_obs':>18}{'f1_macro':>18}")
    for a in order:
        b = summary.get(a, {})
        def cell(m):
            if m not in b:
                return "-"
            e = b[m]
            s = f"{e['mean']:.3f}"
            if "delta_vs_full" in e:
                s += f" ({e['delta_vs_full']:+.3f})"
            return s
        logger.info(f"{a:<18}{cell('r2_obs'):>18}{cell('f1_macro'):>18}")
    logger.info(f"\nwrote {out}/summary.json, rows.csv and the per-metric tables")
    logger.info("Report the fold-paired delta and its Wilcoxon p, not two means "
                "side by side. An arm whose delta sits inside the noise is a "
                "legitimate result; say so.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
