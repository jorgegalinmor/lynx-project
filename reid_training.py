# reid_training.py
# Reconstructed from bytecode
from __future__ import annotations
from itertools import chain
import math
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Callable

import optuna
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset
import torchvision.transforms.v2 as T
from torchvision.transforms.v2 import functional as F
import timm
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.manifold import TSNE

from wildlife_tools.data.dataset import FeatureDataset, WildlifeDataset
from wildlife_tools.train.trainer import BasicTrainer, set_seed
from wildlife_tools.train.objective import ArcFaceLoss, TripletLoss
from wildlife_tools.features import (
    SuperPointExtractor, SiftExtractor, AlikedExtractor, DiskExtractor, DeepFeatures
)
from wildlife_tools.similarity import CosineSimilarity, MatchLOFTR, MatchLightGlue
from wildlife_tools.similarity.wildfusion import SimilarityPipeline, WildFusion
from wildlife_tools.similarity.calibration import IsotonicCalibration
from wildlife_tools.train.callbacks import EpochCheckpoint, EpochLog, EpochCallbacks
from validation_figures import make_validation_report


def build_backbone(
    backbone_name: str,
    pretrained: bool = False,
    img_size: int = 224,
    grad_checkpointing: bool = False
) -> Tuple[torch.nn.Module, int]:
    """
    Create a backbone that outputs embeddings (num_classes=0),
    and return (model, embedding_dim).
    
    Handles:
    - Standard timm models
    - HuggingFace Hub models with timm-compatible configs (e.g., MegaDescriptor)
    - Custom HuggingFace Transformers models (e.g., MiewID) via auto_map
    """
    is_hf_hub = backbone_name.startswith("hf-hub:")
    
    if is_hf_hub:
        repo_id = backbone_name.replace("hf-hub:", "")
        
        # Check if it's a custom HF model (has auto_map) or timm-compatible
        from huggingface_hub import hf_hub_download
        import json
        
        config_path = hf_hub_download(repo_id=repo_id, filename="config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        if "auto_map" in config and "AutoModel" in config["auto_map"]:
            # This is a custom HuggingFace Transformers model
            print(f"[INFO] Loading custom HF model: {repo_id}")
            from transformers import AutoModel
            
            model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
            
            # Always determine embedding dimension by running a forward pass
            # Config values like fc_dim may not match actual model output
            model.eval()
            with torch.no_grad():
                x = torch.zeros(1, 3, img_size, img_size)
                y = model(x)
                if isinstance(y, dict):
                    # Some models return dicts
                    y = y.get("embeddings") or y.get("last_hidden_state") or list(y.values())[0]
                emb = y.shape[-1]
            
            print(f"[INFO] Detected embedding dimension: {emb}")
            
            if grad_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
            
            return model, int(emb)
        else:
            # Standard timm-compatible HF model (has 'architecture' key)
            model = timm.create_model(backbone_name, num_classes=0, pretrained=pretrained)
    else:
        # Standard timm model
        model = timm.create_model(backbone_name, num_classes=0, pretrained=pretrained)
    
    if grad_checkpointing and hasattr(model, 'set_grad_checkpointing'):
        model.set_grad_checkpointing(True)
    
    # Determine embedding dimension
    emb = getattr(model, 'num_features', None)
    if emb is None:
        model.eval()
        with torch.no_grad():
            x = torch.zeros(1, 3, img_size, img_size)
            y = model(x)
            emb = y.shape[1]
    
    return model, int(emb)


def make_transforms(img_size: int = 224) -> Tuple[T.Compose, T.Compose]:
    """
    Validation uses letterbox-equivalent:
      Resize(img_size, max_size=img_size) + CenterCrop(img_size)
    Training adds augmentations.
    """
    train_rest = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_rest = T.Compose([
        T.Resize(img_size),
        T.CenterCrop(img_size),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_rest, val_rest


class DynamicMarginArcFace(torch.nn.Module):
    """
    ArcFace loss with dynamic margin scheduling (like MiewID).
    Margin increases linearly from margin_start to margin_end over training.
    """
    
    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        margin_start: float = 0.5,
        margin_end: float = 1.0,
        scale: float = 51.0,
        total_steps: Optional[int] = None
    ):
        super().__init__()
        self.arcface = ArcFaceLoss(
            num_classes=num_classes,
            embedding_size=embedding_size,
            margin=margin_start,
            scale=scale
        )
        self.margin_start = margin_start
        self.margin_end = margin_end
        self.scale = scale
        self.total_steps = total_steps
        self._current_step = 0
    
    def set_total_steps(self, total_steps: int):
        """Set total training steps for margin scheduling."""
        self.total_steps = total_steps
    
    def step(self):
        """Update margin based on current training progress."""
        self._current_step += 1
        if self.total_steps is not None and self.total_steps > 0:
            progress = min(1.0, self._current_step / self.total_steps)
            new_margin = self.margin_start + progress * (self.margin_end - self.margin_start)
            # Update the margin in the underlying ArcFaceLoss
            if hasattr(self.arcface, 'm'):
                self.arcface.m = new_margin
            elif hasattr(self.arcface, 'margin'):
                self.arcface.margin = new_margin
    
    def get_current_margin(self) -> float:
        """Get current margin value."""
        if hasattr(self.arcface, 'm'):
            return self.arcface.m
        elif hasattr(self.arcface, 'margin'):
            return self.arcface.margin
        return self.margin_start
    
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.arcface(embeddings, labels)
    
    def parameters(self):
        return self.arcface.parameters()


def build_objective(
    loss_type: str,
    num_classes: int,
    embedding_dim: int,
    params: Dict[str, object]
) -> torch.nn.Module:
    """Build loss function based on loss_type."""
    if loss_type == "arcface":
        # MiewID-style defaults: scale=51, dynamic margin from 0.5 to 1.0
        margin_start = params.get("margin_start", params.get("margin", 0.5))
        margin_end = params.get("margin_end", 1.0)
        scale = params.get("scale", 51)  # MiewID default
        use_dynamic_margin = params.get("dynamic_margin", True)
        
        if use_dynamic_margin:
            return DynamicMarginArcFace(
                num_classes=num_classes,
                embedding_size=embedding_dim,
                margin_start=margin_start,
                margin_end=margin_end,
                scale=scale
            )
        else:
            margin = params.get("margin", 0.5)
            return ArcFaceLoss(num_classes=num_classes, embedding_size=embedding_dim, margin=margin, scale=scale)
    elif loss_type == "triplet":
        mining = params.get("mining", "semi-hard")
        margin = params.get("margin", 0.2)
        distance = params.get("distance", "cosine")
        return TripletLoss(margin=margin, mining=mining, distance=distance)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


def eval_reid(
    backbone: torch.nn.Module,
    dataset: WildlifeDataset,
    device: str = "cuda",
    wildfusion: bool = False,
    wildfusion_metric: Optional[WildFusion] = None
) -> Dict[str, float]:
    """Evaluate re-identification performance."""
    # Use num_workers=0 to avoid multiprocessing deadlock with CUDA after training
    feature_extractor = DeepFeatures(backbone, device=device, num_workers=0)
    feats = feature_extractor(dataset)
    
    # DeepFeatures returns a FeatureDataset with .features attribute
    if hasattr(feats, 'features'):
        feature_vecs = feats.features
    elif isinstance(feats, np.ndarray):
        feature_vecs = feats
    else:
        # Handle list of (feature, label) tuples
        feats_list = list(feats)
        if len(feats_list) > 0 and isinstance(feats_list[0], tuple):
            feature_vecs = np.stack([f[0] for f in feats_list])
        else:
            feature_vecs = np.stack(feats_list)
    
    if len(feature_vecs) == 0:
        raise ValueError("DeepFeatures returned an empty feature list")
    
    if len(feature_vecs.shape) != 2:
        raise ValueError(f"Expected features to be 2D (N,D), got shape {feature_vecs.shape}")
    
    labels = dataset.labels
    if len(feature_vecs) != len(labels):
        raise ValueError(f"Feature count {len(feature_vecs)} != label count {len(labels)}; check DeepFeatures output vs dataset size.")
    
    # Split into query and gallery
    groups = {}
    for i, lab in enumerate(labels):
        if lab not in groups:
            groups[lab] = []
        groups[lab].append(i)
    
    rng = np.random.default_rng(0)
    q_idx = []
    g_idx = []
    for lab, idxs in groups.items():
        if len(idxs) >= 2:
            q = rng.choice(idxs)
            q_idx.append(q)
            g_idx.extend([i for i in idxs if i != q])
    
    Fq = feature_vecs[q_idx]
    Fg = feature_vecs[g_idx]
    yq = [labels[i] for i in q_idx]
    yg = [labels[i] for i in g_idx]
    
    # Create metadata DataFrames for FeatureDataset (requires DataFrame, not list)
    q_metadata = pd.DataFrame({'identity': yq})
    g_metadata = pd.DataFrame({'identity': yg})
    
    if wildfusion and wildfusion_metric is not None:
        col_label = getattr(dataset, 'col_label', 'identity')
        q_meta = dataset.metadata.iloc[q_idx].copy()
        g_meta = dataset.metadata.iloc[g_idx].copy()
        root = getattr(dataset, 'root', None)
        
        wf_transform = T.Compose([
            T.Resize(224),
            T.CenterCrop(224),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
        ])
        query_ds = WildlifeDataset(q_meta, root=root, col_label=col_label, transform=wf_transform)
        gallery_ds = WildlifeDataset(g_meta, root=root, col_label=col_label, transform=wf_transform)
        
        sim = wildfusion_metric(query_ds, gallery_ds)
    else:
        # Cosine similarity
        sim = CosineSimilarity()(
            FeatureDataset(Fq, q_metadata),
            FeatureDataset(Fg, g_metadata)
        )
    
    query_fd = FeatureDataset(Fq, q_metadata)
    gallery_fd = FeatureDataset(Fg, g_metadata)
    
    # Compute top-1 accuracy and mAP
    top1 = 0
    aps = []
    for i in range(len(yq)):
        order = np.argsort(-sim[i])
        hits = np.array([yg[j] == yq[i] for j in order])
        if hits[0]:
            top1 += 1
        # AP
        prec = np.cumsum(hits) / (np.arange(len(hits)) + 1)
        aps.append(np.sum(prec * hits) / max(1, np.sum(hits)))
    
    return {
        "top1": top1 / len(yq),
        "mAP": np.mean(aps),
    }


def _build_stratify_labels(
    df: pd.DataFrame,
    stratify_col: Optional[str],
    min_group_size: int = 2
) -> np.ndarray:
    """
    Returns y for stratification:
      - if stratify_col is given, uses that column's values;
      - otherwise uses 'identity' column.
    """
    if stratify_col is not None and stratify_col not in df.columns:
        raise ValueError(f"stratify_col '{stratify_col}' not found in dataframe.")
    
    col = stratify_col if stratify_col is not None else 'identity'
    counts = df[col].value_counts()
    tmp = df[col].map(counts)
    bins = pd.cut(tmp, bins=[0, min_group_size, 5, 10, float('inf')], labels=['n', 'small', 'medium', 'large'])
    return bins.values


def _drop_rare_identities(
    df: pd.DataFrame,
    id_col: str = 'identity',
    min_images: int = 2
) -> pd.DataFrame:
    """Drop identities with fewer than min_images."""
    cnt = df[id_col].value_counts()
    keep_ids = cnt[cnt >= min_images].index
    return df[df[id_col].isin(keep_ids)].copy()


def _add_training_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'training_label' column that combines identity with orientation
    when orientation is available and not None/NaN.
    
    For training, we want to distinguish between different orientations of the
    same individual (e.g., 'lynx_001_left' vs 'lynx_001_right').
    For validation, we still use just 'identity' for mAP/top1 computation.
    
    Args:
        df: DataFrame with 'identity' column and optionally 'orientation' column
        
    Returns:
        DataFrame with added 'training_label' column
    """
    df = df.copy()
    
    if 'orientation' in df.columns:
        # Create combined label where orientation is available
        def combine_label(row):
            identity = row['identity']
            orientation = row.get('orientation')
            if orientation is not None and pd.notna(orientation) and str(orientation).strip():
                return f"{identity}_{orientation}"
            return identity
        
        df['training_label'] = df.apply(combine_label, axis=1)
        
        # Log statistics
        n_with_orientation = (df['training_label'] != df['identity']).sum()
        print(f"[INFO] Training labels: {n_with_orientation}/{len(df)} samples have orientation info")
        print(f"[INFO] Unique identities: {df['identity'].nunique()}, Unique training labels: {df['training_label'].nunique()}")
    else:
        df['training_label'] = df['identity']
        print(f"[INFO] No orientation column found, using identity as training label")
    
    return df


class CustomTrainer(BasicTrainer):
    """Custom trainer with periodic evaluation support."""
    
    def __init__(
        self,
        dataset,
        model,
        objective,
        optimizer,
        epochs,
        scheduler=None,
        device="cuda",
        batch_size=128,
        num_workers=1,
        accumulation_steps=1,
        epoch_callback=None,
        eval_interval_ratio=0.1,
        periodic_eval_callback=None,
        use_amp=False,
        grad_clip_norm: float = 1.0
    ):
        super().__init__(
            dataset=dataset,
            model=model,
            objective=objective,
            optimizer=optimizer,
            epochs=epochs,
            scheduler=scheduler,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            accumulation_steps=accumulation_steps,
            epoch_callback=epoch_callback
        )
        self.eval_interval_ratio = eval_interval_ratio
        self.periodic_eval_callback = periodic_eval_callback
        self.use_amp = use_amp
        self.grad_clip_norm = grad_clip_norm
        self.scaler = torch.amp.GradScaler() if use_amp and device == "cuda" else None
        self._step = 0
    
    def train(self):
        """Override train to add step-level tracking."""
        loader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )
        total_steps = len(loader) * self.epochs
        self.eval_interval = max(1, int(total_steps * self.eval_interval_ratio))
        print(f"Total steps: {total_steps}, Eval interval: {self.eval_interval}")
        
        # Set total steps for dynamic margin scheduling
        if hasattr(self.objective, 'set_total_steps'):
            self.objective.set_total_steps(total_steps)
            print(f"[INFO] Dynamic margin enabled: {self.objective.margin_start} -> {self.objective.margin_end}")
        
        for e in range(self.epochs):
            epoch_data = self._train_epoch(loader)
            self.epoch += 1
            if self.scheduler:
                self.scheduler.step()
            if self.epoch_callback:
                self.epoch_callback(self, epoch_data=epoch_data)
    
    def _train_epoch(self, loader):
        self.model.train()
        losses = []
        
        # Detect if running in interactive TTY (disable progress bar in SLURM/non-TTY)
        is_tty = sys.stdout.isatty()
        
        # Use leave=False and position=0 to keep a single updating line per epoch
        # Disable tqdm entirely in non-TTY environments (SLURM) to avoid line spam
        pbar = tqdm(
            loader,
            desc=f"Epoch {self.epoch}",
            leave=False,
            position=0,
            file=sys.stdout,
            dynamic_ncols=True,
            disable=not is_tty,  # Disable progress bar in non-TTY (SLURM)
            mininterval=5.0  # Reduce update frequency
        )
        for i, batch in enumerate(pbar):
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp and self.device == "cuda":
                with torch.amp.autocast("cuda"):
                    out = self.model(x)
                    loss = self.objective(out, y)
                self.scaler.scale(loss).backward()
                # Unscale before clipping
                self.scaler.unscale_(self.optimizer)
                # Gradient clipping to prevent NaN
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.objective.parameters()),
                    self.grad_clip_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                out = self.model(x)
                loss = self.objective(out, y)
                loss.backward()
                # Gradient clipping to prevent NaN
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.objective.parameters()),
                    self.grad_clip_norm
                )
                self.optimizer.step()
            
            # Step dynamic margin scheduler
            if hasattr(self.objective, 'step'):
                self.objective.step()
            
            # Check for NaN loss and skip if needed
            loss_val = loss.item()
            if math.isnan(loss_val):
                tqdm.write(f"[WARNING] NaN loss at step {self._step}, skipping...")
                continue
            
            losses.append(loss_val)
            self._step += 1
            
            # Only evaluate at specified intervals
            if self.periodic_eval_callback is not None and self._step % self.eval_interval == 0:
                self.periodic_eval_callback(self._step, loss_val)
        
        avg_loss = np.mean(losses) if losses else float('nan')
        
        # Print epoch summary when tqdm is disabled (non-TTY/SLURM)
        if not is_tty:
            print(f"Epoch {self.epoch}: avg_loss={avg_loss:.4f}, batches={len(losses)}")
        
        return {"train_loss_epoch_avg": avg_loss}


class PeriodicEvaluator:
    """Callback for periodic evaluation during training."""
    
    def __init__(self, model, test_dataset, device, wildfusion=False, wildfusion_metric=None, use_amp=False):
        self.model = model
        self.test_dataset = test_dataset
        self.device = device
        self.wildfusion = wildfusion
        self.wildfusion_metric = wildfusion_metric
        self.use_amp = use_amp
        self.history = []
    
    def __call__(self, step, train_loss):
        tqdm.write(f"Evaluating at step {step}...")
        self.model.eval()
        
        # When using AMP, run evaluation in no_grad context
        with torch.no_grad():
            metrics = eval_reid(
                self.model,
                self.test_dataset,
                device=self.device,
                wildfusion=self.wildfusion,
                wildfusion_metric=self.wildfusion_metric
            )
        
        # Fully restore model to float32 (DeepFeatures may convert to half)
        # Use .to() to ensure all parameters AND buffers are restored
        self.model.to(device=self.device, dtype=torch.float32)
        
        self.model.train()
        
        metrics['step'] = step
        metrics['train_loss'] = train_loss
        self.history.append(metrics)
        
        tqdm.write(f"Step {step}: Loss={train_loss:.4f}, top1={metrics['top1']:.4f}, mAP={metrics['mAP']:.4f}")
        return metrics
    
    def plot(self):
        if not self.history:
            return None
        
        df = pd.DataFrame(self.history)
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        color = 'tab:red'
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Training Loss', color=color)
        ax1.plot(df['step'], df['train_loss'], color=color, label='Train Loss')
        ax1.tick_params(axis='y', labelcolor=color)
        
        ax2 = ax1.twinx()
        colors = ['tab:blue', 'tab:green']
        metric_keys = [k for k in df.columns if k not in ['step', 'train_loss']]
        for i, key in enumerate(metric_keys):
            ax2.plot(df['step'], df[key], color=colors[i % len(colors)], label=key)
        ax2.set_ylabel('Metrics')
        ax2.legend(loc='upper right')
        
        plt.title('Training Progress')
        plt.tight_layout()
        return fig


def hyperparam_search(
    train_df: pd.DataFrame,
    transforms: Tuple[T.Compose, T.Compose],
    backbone_name: str = "swin_tiny_patch4_window7_224",
    img_size: int = 224,
    pretrained: bool = False,
    device: str = "cuda",
    loss_type: str = "arcface",
    embedding_dim: Optional[int] = None,
    val_split: float = 0.2,
    epochs: int = 10,
    batch_size: int = 128,
    num_workers: int = 8,
    seed: int = 0,
    stratify_col: Optional[str] = None,
    accumulation_steps: int = 4,
    use_amp: bool = False,
    grad_checkpointing: bool = False,
    n_trials: int = 100,
    optimizer_name: str = "sgd",
    dynamic_margin: bool = True
) -> Dict[str, object]:
    """
    Hyperparameter search using Optuna with a single train/val split.
    
    Optimizes hyperparameters to maximize mAP using Bayesian optimization.
    
    Args:
        train_df: Training dataframe with 'identity' column
        transforms: Tuple of (train_transform, val_transform)
        backbone_name: Name of the backbone model
        img_size: Input image size
        pretrained: Whether to use pretrained weights
        device: Device to train on ('cuda' or 'cpu')
        loss_type: Loss function type ('arcface' or 'triplet')
        embedding_dim: Embedding dimension (auto-detected if None)
        val_split: Fraction of data to use for validation (default: 0.2)
        epochs: Number of training epochs per trial
        batch_size: Batch size for training
        num_workers: Number of data loader workers
        seed: Random seed for reproducibility
        stratify_col: Column to stratify splits by
        accumulation_steps: Gradient accumulation steps
        use_amp: Whether to use automatic mixed precision
        grad_checkpointing: Whether to use gradient checkpointing
        n_trials: Number of Optuna trials (default: 100)
        optimizer_name: Optimizer to use ('sgd' or 'adamw')
        dynamic_margin: For ArcFace, whether to use dynamic margin scheduling.
                       If False, uses static margin (only margin_start is used).
    
    Returns:
        Dict with 'params' (best hyperparameters) and 'score' (best mAP)
    """
    set_seed(seed)
    
    lt = loss_type.lower()
    
    # Create a single train/val split using StratifiedGroupKFold with n_splits based on val_split
    # We use n_splits = int(1/val_split) to get approximately val_split fraction for validation
    y = _build_stratify_labels(train_df, stratify_col)
    groups = train_df['identity'].values
    
    # Calculate n_splits to achieve approximately val_split validation fraction
    n_splits_calc = max(2, int(1 / val_split))
    skf = StratifiedGroupKFold(n_splits=n_splits_calc, shuffle=True, random_state=seed)
    
    # Get just the first split (single train/val split)
    tr_idx, va_idx = next(iter(skf.split(train_df, y, groups)))
    tr_sub = train_df.iloc[tr_idx]
    va_sub = train_df.iloc[va_idx]
    
    print(f"[Optuna] Train/Val split: {len(tr_sub)} train, {len(va_sub)} val samples")
    print(f"[Optuna] Train identities: {tr_sub['identity'].nunique()}, Val identities: {va_sub['identity'].nunique()}")
    
    # Add training labels (identity + orientation for training)
    tr_sub = _add_training_label(tr_sub)
    
    # Pre-create validation dataset (same for all trials) - uses identity only
    va_ds = WildlifeDataset(va_sub, transform=transforms[1], col_label='identity')
    
    def objective(trial: optuna.Trial) -> float:
        """Optuna objective function to maximize mAP."""
        
        # Suggest optimizer choice
        optimizer_choice = trial.suggest_categorical("optimizer", ["sgd", "adamw"])
        dynamic_margin_choice = trial.suggest_categorical("dynamic_margin", [True, False]) if lt == "arcface" else False
        
        # Suggest learning rate based on optimizer (SGD typically uses higher LR than AdamW)
        if optimizer_choice == "sgd":
            lr = trial.suggest_float("lr", 1e-6, 1e-5, log=True)
        else:  # adamw
            lr = trial.suggest_float("lr", 1e-6, 1e-5, log=True)
        
        # Suggest hyperparameters based on loss type
        if lt == "arcface":
            hp = {
                "lr": lr,
                "margin_start": trial.suggest_float("margin_start", 0.3, 0.7),
                "scale": trial.suggest_int("scale", 30, 64),
                "dynamic_margin": dynamic_margin_choice,
                "optimizer": optimizer_choice,
            }
            if dynamic_margin:
                # Ensure margin_end >= margin_start
                hp["margin_end"] = trial.suggest_float("margin_end", hp["margin_start"], 1.2)
            else:
                # Static margin: margin_end equals margin_start (no scheduling)
                hp["margin_end"] = hp["margin_start"]
        elif lt == "triplet":
            hp = {
                "lr": lr,
                "margin": trial.suggest_float("margin", 0.05, 0.5),
                "mining": trial.suggest_categorical("mining", ["semi-hard", "hard"]),
                "optimizer": optimizer_choice,
            }
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
        
        # Create training dataset - uses training_label (identity + orientation)
        tr_ds = WildlifeDataset(tr_sub, transform=transforms[0], col_label='training_label')
        
        # Build model fresh for each trial
        model, emb_dim = build_backbone(backbone_name, pretrained, img_size, grad_checkpointing)
        embedding_dim_trial = embedding_dim if embedding_dim is not None else emb_dim
        
        loss_objective = build_objective(
            loss_type,
            num_classes=tr_sub['training_label'].nunique(),
            embedding_dim=embedding_dim_trial,
            params=hp
        )
        
        lr = hp["lr"]
        if optimizer_choice == "sgd":
            optimizer = torch.optim.SGD(
                list(model.parameters()) + list(loss_objective.parameters()),
                lr=lr, momentum=0.9, weight_decay=0.05
            )
        else:
            optimizer = torch.optim.AdamW(
                list(model.parameters()) + list(loss_objective.parameters()),
                lr=lr, weight_decay=0.05
            )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        epoch_cb = EpochCallbacks([EpochLog("logs-hpcv")])
        
        trainer = CustomTrainer(
            dataset=tr_ds,
            model=model,
            objective=loss_objective,
            optimizer=optimizer,
            epochs=epochs,
            scheduler=scheduler,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            epoch_callback=epoch_cb,
            use_amp=use_amp
        )
        trainer.train()
        
        # Evaluate on validation set
        score = eval_reid(model, va_ds, device=device)["mAP"]
        
        return score
    
    # Create Optuna study to maximize mAP
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    )
    
    # Optimize with progress bar
    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=True,
        callbacks=[lambda study, trial: print(
            f"Trial {trial.number}: mAP={trial.value:.4f}" if trial.value is not None else f"Trial {trial.number}: pruned"
        )]
    )
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Optuna Hyperparameter Search Complete")
    print(f"{'='*50}")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best mAP: {study.best_value:.4f}")
    print(f"Best hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    print(f"{'='*50}\n")
    
    # Build result dict matching expected format
    best_params = dict(study.best_params)
    # Add dynamic_margin flag to params for ArcFace
    if lt == "arcface":
        best_params["dynamic_margin"] = dynamic_margin
    
    return {
        "params": best_params,
        "score": study.best_value,
    }


def wildfusion_pipeline(model: torch.nn.Module, img_size: int = 224) -> WildFusion:
    """Build WildFusion metric using the trained model."""
    transforms = T.Compose([
        T.Resize(img_size),
        T.CenterCrop(img_size),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
    ])
    
    pipelines = [
        SimilarityPipeline(SuperPointExtractor(), MatchLightGlue(extractor="superpoint")),
        SimilarityPipeline(AlikedExtractor(), MatchLightGlue(extractor="aliked")),
        SimilarityPipeline(DiskExtractor(), MatchLightGlue(extractor="disk")),
        SimilarityPipeline(SiftExtractor(), MatchLightGlue(extractor="sift")),
    ]
    
    priority_pipeline = SimilarityPipeline(
        DeepFeatures(model, device="cuda", num_workers=0),
        CosineSimilarity()
    )
    
    wildfusion = WildFusion(
        pipelines=pipelines,
        priority_pipeline=priority_pipeline,
        calibration=IsotonicCalibration(),
        mode="outdoor"
    )
    
    return wildfusion


def build_wildfusion_calibration_datasets(
    dataset: WildlifeDataset,
    max_ids: int = 200,
    max_per_id: int = 3,
    seed: int = 0
) -> Tuple[WildlifeDataset, WildlifeDataset]:
    """
    Build smaller, disjoint WildlifeDataset objects for WildFusion calibration.

    - Use up to `max_ids` identities
    - Use up to `max_per_id` images per identity for query/gallery
    """
    labels = dataset.labels
    unique_ids = list(set(labels))
    
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_ids)
    unique_ids = unique_ids[:max_ids]
    
    q_indices = []
    g_indices = []
    
    for lab in unique_ids:
        idxs = [i for i in range(len(labels)) if labels[i] == lab]
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        q_indices.append(idxs[0])
        g_indices.extend(idxs[1:max_per_id+1])
    
    if len(q_indices) == 0 or len(g_indices) == 0:
        raise ValueError("Not enough data to build WildFusion calibration datasets.")
    
    q_meta = dataset.metadata.iloc[q_indices].copy()
    g_meta = dataset.metadata.iloc[g_indices].copy()
    
    root = getattr(dataset, 'root', None)
    col_label = getattr(dataset, 'col_label', 'identity')
    transform = dataset.transform
    
    calib_q_ds = WildlifeDataset(q_meta, root=root, col_label=col_label, transform=transform)
    calib_g_ds = WildlifeDataset(g_meta, root=root, col_label=col_label, transform=transform)
    
    return calib_q_ds, calib_g_ds


@dataclass
class TrainResult:
    model: torch.nn.Module
    metrics: Dict[str, float]
    figures: Dict[str, object]
    hparams: Dict[str, object]


def run_experiment(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    finetune_df: Optional[pd.DataFrame] = None,
    transforms: Optional[Tuple[T.Compose, T.Compose]] = None,
    model: Optional[torch.nn.Module] = None,
    loss_type: str = "arcface",
    hparam_cv: bool = True,
    epochs: int = 50,
    finetune_epochs: int = 10,
    batch_size: int = 128,
    num_workers: int = 8,
    device: str = "cuda",
    backbone_name: str = "swin_tiny_patch4_window7_224",
    img_size: int = 224,
    accumulation_steps: int = 4,
    use_amp: bool = False,
    grad_checkpointing: bool = False,
    pretrained_backbone: bool = False,
    embedding_dim: Optional[int] = None,
    seed: int = 0,
    stratify_col: Optional[str] = None,
    grid: Optional[Dict[str, list]] = None,
    wildfusion: bool = False,
    optimizer_name: str = "sgd",
    n_trials: int = 100
) -> TrainResult:
    """Main experiment runner."""
    set_seed(seed)
    
    if transforms is None:
        transforms = make_transforms(img_size)
    
    # Hyperparameter search
    if hparam_cv:
        hparams = hyperparam_search(
            train_df=train_df,
            transforms=transforms,
            backbone_name=backbone_name,
            img_size=img_size,
            pretrained=pretrained_backbone,
            device=device,
            loss_type=loss_type,
            embedding_dim=embedding_dim,
            val_split=0.2,
            epochs=epochs // 2,  # Shorter for HP search
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            stratify_col=stratify_col,
            accumulation_steps=accumulation_steps,
            use_amp=use_amp,
            grad_checkpointing=grad_checkpointing,
            n_trials=n_trials,
            optimizer_name=optimizer_name
        )
        best = hparams["params"]
    else:
        best = grid if grid is not None else {}
        hparams = {"params": best, "score": 0.0}
    
    # Build model
    if model is None:
        model, backbone_emb = build_backbone(backbone_name, pretrained_backbone, img_size, grad_checkpointing)
    else:
        backbone_emb = embedding_dim if embedding_dim is not None else 768
    
    embedding_dim = embedding_dim if embedding_dim is not None else backbone_emb
    
    # Add training labels to train_df (identity + orientation for training)
    train_df = _add_training_label(train_df)
    
    # Create datasets
    # Training uses training_label (identity + orientation when available)
    tr_ds = WildlifeDataset(train_df, transform=transforms[0], col_label='training_label')
    # Validation uses identity only for mAP/top1 computation
    te_ds = WildlifeDataset(test_df, transform=transforms[1], col_label='identity')
    
    # Build objective - num_classes based on training_label (more classes with orientation)
    objective = build_objective(
        loss_type,
        num_classes=train_df['training_label'].nunique(),
        embedding_dim=embedding_dim,
        params=best
    )
    
    # Optimizer - use optimizer from hyperparameter search if available
    lr = best.get("lr", 0.001)
    selected_optimizer = best.get("optimizer", optimizer_name)
    params = list(model.parameters()) + list(objective.parameters())
    if selected_optimizer == "sgd":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    elif selected_optimizer == "adamw":
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown optimizer: {selected_optimizer}")
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    epoch_cb = EpochCallbacks([EpochLog("logs"), EpochCheckpoint("logs", save_step=25)])
    
    # WildFusion setup
    wildfusion_metric = None
    if wildfusion:
        calib_q_ds, calib_g_ds = build_wildfusion_calibration_datasets(tr_ds, max_ids=200, max_per_id=3, seed=seed)
        wildfusion_metric = wildfusion_pipeline(model, img_size)
        wildfusion_metric.fit(calib_q_ds, calib_g_ds)
    
    # Periodic evaluator
    periodic_evaluator = PeriodicEvaluator(
        model=model,
        test_dataset=te_ds,
        device=device,
        wildfusion=wildfusion,
        wildfusion_metric=wildfusion_metric,
        use_amp=use_amp
    )
    
    # Train
    trainer = CustomTrainer(
        dataset=tr_ds,
        model=model,
        objective=objective,
        optimizer=optimizer,
        epochs=epochs,
        scheduler=scheduler,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        epoch_callback=epoch_cb,
        periodic_eval_callback=periodic_evaluator,
        use_amp=use_amp
    )
    trainer.train()
    
    # Finetune if provided
    if finetune_df is not None and finetune_epochs > 0:
        # Add training labels to finetune_df (identity + orientation)
        finetune_df = _add_training_label(finetune_df)
        ft_ds = WildlifeDataset(finetune_df, transform=transforms[0], col_label='training_label')
        ft_obj = build_objective(
            loss_type,
            num_classes=finetune_df['training_label'].nunique(),
            embedding_dim=embedding_dim,
            params=best
        )
        
        ft_lr = lr * 0.1
        ft_params = list(model.parameters()) + list(ft_obj.parameters())
        if selected_optimizer == "sgd":
            ft_opt = torch.optim.SGD(ft_params, lr=ft_lr, momentum=0.9, weight_decay=1e-4)
        else:
            ft_opt = torch.optim.AdamW(ft_params, lr=ft_lr, weight_decay=1e-4)
        
        ft_sch = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=finetune_epochs)
        ft_epoch_cb = EpochCallbacks([EpochLog("logs-ft")])
        
        ft_trainer = CustomTrainer(
            dataset=ft_ds,
            model=model,
            objective=ft_obj,
            optimizer=ft_opt,
            epochs=finetune_epochs,
            scheduler=ft_sch,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            epoch_callback=ft_epoch_cb,
            use_amp=use_amp
        )
        ft_trainer.train()
    
    # Final evaluation
    model.eval()
    metrics = eval_reid(model, te_ds, device=device, wildfusion=wildfusion, wildfusion_metric=wildfusion_metric)
    
    # Generate figures
    figures = {}
    evolution_fig = periodic_evaluator.plot()
    if evolution_fig is not None:
        figures["training_evolution"] = evolution_fig
    
    # Determine model_type for validation report
    # megadescriptor is swin-based, miewid is efficientnet-based
    backbone_lower = backbone_name.lower()
    if "swin" in backbone_lower or "megadescriptor" in backbone_lower:
        model_type = "swin"
    elif "efficient" in backbone_lower or "miewid" in backbone_lower:
        model_type = "efficientnet"
    else:
        model_type = "swin"  # default
    
    # Add validation report figures
    figures.update(make_validation_report(
        model, te_ds, device=device,
        model_type=model_type,
        loss_type=loss_type,
        wildfusion_metric=wildfusion_metric
    ))
    
    return TrainResult(
        model=model,
        metrics=metrics,
        figures=figures,
        hparams=hparams
    )
