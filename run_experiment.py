#!/usr/bin/env python
"""
CLI wrapper to run a ReID experiment on a chosen dataset and save results.

Usage example:

  python run_reid_experiment.py \
      --dataset iberian \
      --out-root runs \
      --loss-type arcface \
      --epochs 50 \
      --batch-size 128 \
      --device cuda \
      --backbone-name swin_tiny_patch4_window7_224 \
      --pretrained-backbone \
      --save-fig-pickles

You can also point --grid to a JSON file or JSON string describing the
hyperparameter grid for run_experiment.
"""

import warnings

# Silence common PyTorch/HuggingFace warnings
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
warnings.filterwarnings("ignore", message=".*DataLoader will create.*worker.*")
warnings.filterwarnings("ignore", message=".*suggested max number of worker.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.module")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.utils.data.dataloader")

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

import torch  # only needed so the script fails fast if env is wrong

from dataset_loader import (
    load_czech_dataset,
    load_iberian_dataset,
    load_w10k_dataset,
    load_clef25_dataset,
    load_w10k_eurolynx_dataset,
    load_w10k_iberlynx_dataset,
    load_w10k_lynx_dataset,
    load_clef25_iberian_dataset,
)
from reid_training import run_experiment
from experiment_results import save_train_result  # your io_train_result.py


# Map CLI dataset names to loader functions
DATASET_LOADERS = {
    "czech": load_czech_dataset,
    "iberian": load_iberian_dataset,
    "w10k": load_w10k_dataset,
    "clef25": load_clef25_dataset,
    "w10k_eurolynx": load_w10k_eurolynx_dataset,
    "w10k_iberlynx": load_w10k_iberlynx_dataset,
    "w10k_lynx": load_w10k_lynx_dataset,
    "clef25_iberian": load_clef25_iberian_dataset,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run ReID experiment on a chosen dataset and save TrainResult."
    )

    # --- Required-ish high-level options ---
    p.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASET_LOADERS.keys()),
        help="Which dataset loader to use.",
    )
    p.add_argument(
        "--out-root",
        required=True,
        help="Root directory where the experiment output folder will be created.",
    )

    # --- run_experiment options (most common) ---
    p.add_argument(
        "--optimizer",
        default="sgd",
        choices=["sgd", "adamw"],
        help="Optimizer to use (sgd or adamw).",
    )
    p.add_argument(
        "--loss-type",
        default="arcface",
        choices=["arcface", "triplet"],
        help="Loss type passed to run_experiment.",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    p.add_argument(
        "--finetune-epochs",
        type=int,
        default=10,
        help="Number of fine-tuning epochs.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for training.",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of DataLoader workers.",
    )
    p.add_argument(
        "--device",
        default="cuda",
        help="Device string passed to run_experiment (e.g. 'cuda', 'cuda:0', 'cpu').",
    )
    p.add_argument(
        "--backbone-name",
        default="swin_tiny_patch4_window7_224",
        help="Backbone name passed to run_experiment.",
    )
    p.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Input image size.",
    )
    p.add_argument(
        "--accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps.",
    )
    p.add_argument(
        "--use-amp",
        action="store_true",
        help="Use Automatic Mixed Precision (AMP) to save memory.",
    )
    p.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Use gradient checkpointing to save memory (trades compute for RAM).",
    )

    # --- CV / hparams ---
    p.add_argument(
        "--hparam-cv",
        dest="hparam_cv",
        action="store_true",
        help="Enable hyperparameter search with Optuna (default: off).",
    )
    p.add_argument(
        "--no-hparam-cv",
        dest="hparam_cv",
        action="store_false",
        help="Disable hyperparameter search.",
    )
    p.set_defaults(hparam_cv=False)

    p.add_argument(
        "--n-trials",
        type=int,
        default=100,
        help="Number of Optuna hyperparameter optimization trials (default: 100).",
    )
    p.add_argument(
        "--grid",
        type=str,
        default=None,
        help=(
            "Hyperparameter grid for run_experiment. Either a path to a JSON file "
            "or a JSON string. Example: '{\"lr\": [1e-3, 1e-4]}'"
        ),
    )

    # --- ArcFace parameters (MiewID-style defaults) ---
    p.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate (default: 0.001, lower to prevent NaN with ArcFace).",
    )
    p.add_argument(
        "--arcface-scale",
        type=float,
        default=51.0,
        help="ArcFace scale parameter (default: 51, MiewID-style).",
    )
    p.add_argument(
        "--arcface-margin-start",
        type=float,
        default=0.5,
        help="ArcFace starting margin for dynamic scheduling (default: 0.5).",
    )
    p.add_argument(
        "--arcface-margin-end",
        type=float,
        default=1.0,
        help="ArcFace ending margin for dynamic scheduling (default: 1.0).",
    )
    p.add_argument(
        "--no-dynamic-margin",
        action="store_true",
        help="Disable dynamic margin scheduling (use fixed margin).",
    )

    # --- Misc run_experiment flags / options ---
    p.add_argument(
        "--pretrained-backbone",
        action="store_true",
        help="If set, pass pretrained_backbone=True.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    p.add_argument(
        "--stratify-col",
        type=str,
        default=None,
        help="Column name to use for stratified splits.",
    )
    p.add_argument(
        "--wildfusion",
        action="store_true",
        help="Use wildfusion pipeline with multiple matchers.",
    )

    # --- Dataset split options ---
    p.add_argument(
        "--finetune-dataset",
        type=str,
        default=None,
        choices=sorted(DATASET_LOADERS.keys()),
        help="Optional dataset to use as finetune_df.",
    )

    # --- Saving options ---
    p.add_argument(
        "--save-fig-pickles",
        action="store_true",
        help="Also save matplotlib Figure pickles along with PNGs.",
    )
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run name. If not given, will use dataset + timestamp.",
    )

    return p.parse_args()


def load_grid(grid_arg: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse the --grid argument: path to JSON or JSON string."""
    if grid_arg is None:
        return None

    path = Path(grid_arg)
    if path.exists():
        with path.open("r") as f:
            return json.load(f)

    # Otherwise treat as JSON string
    return json.loads(grid_arg)


def main() -> None:
    args = parse_args()

    # Resolve output directory: out_root / run_name
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.run_name is not None:
        run_name = args.run_name
    else:
        ts = time.strftime("%Y%m%d-%H%M%S")
        run_name = f"{args.dataset}_{ts}"

    out_dir = out_root / run_name
    out_dir.mkdir(parents=True, exist_ok=False)

    print(f"[INFO] Running experiment on dataset='{args.dataset}'")
    print(f"[INFO] Output directory: {out_dir}")

    # --- Load dataset ---
    loader = DATASET_LOADERS[args.dataset]
    df = loader()

    # Basic split handling (train/test are assumed to exist)
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    finetune_df = None
    if args.finetune_dataset is not None:
        print(f"[INFO] Loading finetune dataset '{args.finetune_dataset}'...")
        ft_loader = DATASET_LOADERS[args.finetune_dataset]
        ft_df_raw = ft_loader()

        if "split" in ft_df_raw.columns:
            finetune_df = ft_df_raw[ft_df_raw["split"] == "train"].copy()
        else:
            finetune_df = ft_df_raw.copy()

        print(f"[INFO] Using finetune dataset '{args.finetune_dataset}' "
              f"with {len(finetune_df)} samples.")

    # --- Optional hyperparameter grid ---
    # If no grid provided, build one from CLI args (MiewID-style defaults)
    if args.grid is not None:
        grid = load_grid(args.grid)
    else:
        # Build default grid with CLI parameters
        grid = {
            "lr": args.lr,
            "scale": args.arcface_scale,
            "margin_start": args.arcface_margin_start,
            "margin_end": args.arcface_margin_end,
            "dynamic_margin": not args.no_dynamic_margin,
        }
        print(f"[INFO] Using ArcFace params: scale={args.arcface_scale}, "
              f"margin={args.arcface_margin_start}->{args.arcface_margin_end}, "
              f"dynamic={not args.no_dynamic_margin}, lr={args.lr}")

    # --- Run experiment ---
    print("[INFO] Starting run_experiment() ...")
    if args.hparam_cv:
        print(f"[INFO] Optuna hyperparameter search enabled with n_trials={args.n_trials}")
    results = run_experiment(
        train_df=train_df,
        test_df=test_df,
        finetune_df=finetune_df,
        transforms=None,              # can be wired via CLI if you want
        model=None,                   # same here
        loss_type=args.loss_type,
        optimizer_name=args.optimizer,
        hparam_cv=args.hparam_cv,
        epochs=args.epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        backbone_name=args.backbone_name,
        img_size=args.img_size,
        accumulation_steps=args.accumulation_steps,
        use_amp=args.use_amp,
        grad_checkpointing=args.grad_checkpointing,
        pretrained_backbone=args.pretrained_backbone,
        seed=args.seed,
        stratify_col=args.stratify_col,
        grid=grid,
        wildfusion=args.wildfusion,
        n_trials=args.n_trials,
    )

    # --- Save TrainResult ---
    print("[INFO] Saving TrainResult ...")
    save_train_result(
        out_dir,
        results,
        save_fig_pickles=args.save_fig_pickles,
    )

    print("[INFO] Done.")


if __name__ == "__main__":
    main()
