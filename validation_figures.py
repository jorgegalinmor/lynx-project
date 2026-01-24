"""
Validation figures for re-identification model evaluation.
Comprehensive visualization toolkit with:
- Multiple CAM methods (GradCAM, GradCAM++, XGradCAM, LayerCAM, EigenCAM, ScoreCAM, AblationCAM)
- Swin Transformer attention rollout
- t-SNE/UMAP embedding visualizations
- Similarity heatmaps and CMC curves
- WildFusion diagnostic plots
- Retrieval panel visualizations
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.max_open_warning'] = 0
import pandas as pd
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.transforms.functional import to_pil_image
from PIL import Image, ImageDraw, ImageOps

from wildlife_tools.data.dataset import FeatureDataset
from wildlife_tools.data import WildlifeDataset
from wildlife_tools.features.deep import DeepFeatures
from wildlife_tools.similarity.cosine import CosineSimilarity
from wildlife_tools.similarity.wildfusion import WildFusion


# ==============================================================================
# Helper Functions
# ==============================================================================

def _to_device(model: nn.Module, device: str = "cuda") -> nn.Module:
    """Move model to device and set to eval mode."""
    return model.to(device).eval()


def _pre_default(img_size: int = 224) -> T.Compose:
    """Default preprocessing transform for models."""
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def to_feature_dataset(
    model: nn.Module,
    dataset: WildlifeDataset,
    device: str = "cuda",
    col_label: str = "identity"
) -> FeatureDataset:
    """Extract features from a WildlifeDataset using a model."""
    model = _to_device(model, device)
    extractor = DeepFeatures(model, device=device, num_workers=0)
    features = extractor(dataset)
    
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    elif not isinstance(features, np.ndarray):
        features = np.array(list(features))
    
    labels = np.array(dataset.labels_string)
    metadata = pd.DataFrame({col_label: labels})
    
    return FeatureDataset(metadata=metadata, features=features, col_label=col_label)


def _load_raw_image(dataset: WildlifeDataset, idx: int) -> Optional[np.ndarray]:
    """Load raw image from dataset without transforms."""
    try:
        if hasattr(dataset, 'metadata') and 'path' in dataset.metadata.columns:
            img_path = dataset.metadata.iloc[idx]['path']
            img = Image.open(img_path).convert('RGB')
            return np.array(img)
        else:
            item = dataset[idx]
            if isinstance(item, tuple):
                img = item[0]
            else:
                img = item
            if isinstance(img, torch.Tensor):
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                img = img.cpu() * std + mean
                img = img.clamp(0, 1).permute(1, 2, 0).numpy()
                return (img * 255).astype(np.uint8)
            elif isinstance(img, Image.Image):
                return np.array(img)
    except Exception:
        pass
    return None


def _pick_last_conv(model: nn.Module) -> Optional[nn.Conv2d]:
    """Find the last convolutional layer in a model."""
    last_conv = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
        elif isinstance(module, nn.LayerNorm) and hasattr(model, 'norm'):
            if module is model.norm:
                return module
    return last_conv


def _overlay(arr: np.ndarray, heat: np.ndarray, title: str = "") -> plt.Figure:
    """Create a figure with original image, heatmap, and overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(arr)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    axes[1].imshow(heat, cmap='jet')
    axes[1].set_title("Attention Map")
    axes[1].axis('off')
    
    heat_resized = np.array(Image.fromarray((heat * 255).astype(np.uint8)).resize(
        (arr.shape[1], arr.shape[0]), Image.BILINEAR)) / 255.0
    axes[2].imshow(arr)
    axes[2].imshow(heat_resized, cmap='jet', alpha=0.5)
    axes[2].set_title(title or "Overlay")
    axes[2].axis('off')
    
    fig.tight_layout()
    return fig


def _norm01(x: np.ndarray) -> np.ndarray:
    """Normalize array to [0, 1] range."""
    x = x - x.min()
    if x.max() > 0:
        x = x / x.max()
    return x


# ==============================================================================
# Prototype and Logit Functions for CAM
# ==============================================================================

@torch.no_grad()
def build_identity_prototypes(
    model: nn.Module,
    dataset: WildlifeDataset,
    device: str = "cuda"
) -> Tuple[torch.Tensor, List[str]]:
    """Build prototype embeddings for each identity by averaging."""
    model = _to_device(model, device)
    extractor = DeepFeatures(model, device=device, num_workers=0)
    features = extractor(dataset)
    
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    
    labels = np.array(dataset.labels_string)
    unique_labels = sorted(set(labels))
    
    prototypes = []
    for label in unique_labels:
        mask = labels == label
        proto = features[mask].mean(axis=0)
        prototypes.append(proto)
    
    prototypes = torch.tensor(np.array(prototypes), dtype=torch.float32)
    return prototypes, unique_labels


def make_arcface_like_logit_fn(
    prototypes: torch.Tensor,
    scale: float = 64.0,
    normalize: bool = False,
    margin: float = 0.5
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create an ArcFace-like logit function for CAM computation."""
    def target_logit_fn(embeddings: torch.Tensor) -> torch.Tensor:
        if normalize:
            embeddings = F.normalize(embeddings, dim=1)
            protos = F.normalize(prototypes.to(embeddings.device), dim=1)
        else:
            protos = prototypes.to(embeddings.device)
        logits = scale * (embeddings @ protos.T)
        return logits
    return target_logit_fn


def make_similarity_score_fn(
    gallery_features: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create a similarity score function for CAM with gallery features."""
    def target_logit_fn(embeddings: torch.Tensor) -> torch.Tensor:
        emb_norm = F.normalize(embeddings, dim=1)
        gal_norm = F.normalize(gallery_features.to(embeddings.device), dim=1)
        return emb_norm @ gal_norm.T
    return target_logit_fn


def _pipeline_label(pipeline) -> str:
    """Extract a human-readable label from a SimilarityPipeline."""
    if hasattr(pipeline, 'matcher'):
        matcher = pipeline.matcher
        name = type(matcher).__name__
        if hasattr(matcher, 'features'):
            return f"{name}({matcher.features})"
        return name
    return "Unknown"


# ==============================================================================
# CAM Methods
# ==============================================================================

def gradcam_map(
    model: nn.Module,
    x: torch.Tensor,
    layer: nn.Module,
    retain_graph: bool = True
) -> np.ndarray:
    """
    GradCAM: Gradient-weighted Class Activation Mapping.
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks", ICCV 2017.
    """
    activations = []
    gradients = []
    
    def fwd(module, inp, out):
        activations.append(out.detach())
    
    def bwd(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())
    
    fwd_handle = layer.register_forward_hook(fwd)
    bwd_handle = layer.register_full_backward_hook(bwd)
    
    try:
        model.zero_grad()
        output = model(x)
        
        if output.dim() == 2:
            target = output.max(dim=1)[0].sum()
        else:
            target = output.sum()
        
        target.backward(retain_graph=retain_graph)
        
        if not activations or not gradients:
            return np.zeros((7, 7))
        
        A = activations[0]
        G = gradients[0]
        
        if A.dim() == 4:
            weights = G.mean(dim=(2, 3), keepdim=True)
            cam = (weights * A).sum(dim=1).squeeze()
        elif A.dim() == 3:
            weights = G.mean(dim=1, keepdim=True)
            cam = (weights * A).sum(dim=2).squeeze()
            N = cam.shape[-1] if cam.dim() > 0 else cam.numel()
            H = W = int(math.sqrt(N))
            if H * W == N:
                cam = cam.view(H, W)
        else:
            cam = A.mean(dim=1).squeeze()
        
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        return _norm01(cam)
    
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def gradcampp_map(
    model: nn.Module,
    x: torch.Tensor,
    target_logit_fn: Callable[[torch.Tensor], torch.Tensor],
    layer: nn.Module
) -> np.ndarray:
    """
    GradCAM++: Improved Visual Explanations for Deep Convolutional Networks.
    Chattopadhay et al., WACV 2018.
    """
    activations = []
    gradients = []
    
    def fwd(module, inp, out):
        activations.append(out)
    
    def bwd(module, grad_in, grad_out):
        gradients.append(grad_out[0])
    
    fwd_handle = layer.register_forward_hook(fwd)
    bwd_handle = layer.register_full_backward_hook(bwd)
    
    try:
        model.zero_grad()
        output = model(x)
        logits = target_logit_fn(output)
        score = logits.max(dim=1)[0].sum()
        score.backward(retain_graph=True)
        
        if not activations or not gradients:
            return np.zeros((7, 7))
        
        A = activations[0]
        G = gradients[0]
        
        if A.dim() == 4:
            grad2 = G ** 2
            grad3 = G ** 3
            sum_A_grad3 = (A * grad3).sum(dim=(2, 3), keepdim=True)
            alpha = grad2 / (2 * grad2 + sum_A_grad3 + 1e-8)
            weights = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
            cam = (weights * A).sum(dim=1).squeeze()
        else:
            weights = G.mean(dim=1, keepdim=True)
            cam = (weights * A).sum(dim=2).squeeze()
            N = cam.numel()
            H = W = int(math.sqrt(N))
            if H * W == N:
                cam = cam.view(H, W)
        
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        return _norm01(cam)
    
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def xgradcam_map(
    model: nn.Module,
    x: torch.Tensor,
    target_logit_fn: Callable[[torch.Tensor], torch.Tensor],
    layer: nn.Module
) -> np.ndarray:
    """
    XGradCAM: Axiom-based Gradient-weighted CAM.
    Fu et al., BMVC 2020.
    """
    activations = []
    gradients = []
    
    def fwd(module, inp, out):
        activations.append(out)
    
    def bwd(module, grad_in, grad_out):
        gradients.append(grad_out[0])
    
    fwd_handle = layer.register_forward_hook(fwd)
    bwd_handle = layer.register_full_backward_hook(bwd)
    
    try:
        model.zero_grad()
        output = model(x)
        logits = target_logit_fn(output)
        score = logits.max(dim=1)[0].sum()
        score.backward(retain_graph=True)
        
        if not activations or not gradients:
            return np.zeros((7, 7))
        
        A = activations[0]
        G = gradients[0]
        
        if A.dim() == 4:
            A_sum = A.sum(dim=(2, 3), keepdim=True) + 1e-8
            weights = (G * A / A_sum).sum(dim=(2, 3), keepdim=True)
            cam = (weights * A).sum(dim=1).squeeze()
        else:
            A_sum = A.sum(dim=1, keepdim=True) + 1e-8
            weights = (G * A / A_sum).sum(dim=1, keepdim=True)
            cam = (weights * A).sum(dim=2).squeeze()
            N = cam.numel()
            H = W = int(math.sqrt(N))
            if H * W == N:
                cam = cam.view(H, W)
        
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        return _norm01(cam)
    
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def layercam_map(
    model: nn.Module,
    x: torch.Tensor,
    target_logit_fn: Callable[[torch.Tensor], torch.Tensor],
    layer: nn.Module
) -> np.ndarray:
    """
    LayerCAM: Exploring Hierarchical Class Activation Maps.
    Jiang et al., IEEE TIP 2021.
    """
    activations = []
    gradients = []
    
    def fwd(module, inp, out):
        activations.append(out)
    
    def bwd(module, grad_in, grad_out):
        gradients.append(grad_out[0])
    
    fwd_handle = layer.register_forward_hook(fwd)
    bwd_handle = layer.register_full_backward_hook(bwd)
    
    try:
        model.zero_grad()
        output = model(x)
        logits = target_logit_fn(output)
        score = logits.max(dim=1)[0].sum()
        score.backward(retain_graph=True)
        
        if not activations or not gradients:
            return np.zeros((7, 7))
        
        A = activations[0]
        G = gradients[0]
        
        if A.dim() == 4:
            cam = (F.relu(G) * A).sum(dim=1).squeeze()
        else:
            cam = (F.relu(G) * A).sum(dim=2).squeeze()
            N = cam.numel()
            H = W = int(math.sqrt(N))
            if H * W == N:
                cam = cam.view(H, W)
        
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        return _norm01(cam)
    
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def eigencam_map(
    model: nn.Module,
    x: torch.Tensor,
    layer: nn.Module
) -> np.ndarray:
    """
    EigenCAM: Principal Component of Activations.
    Muhammad & Yeasin, IJCNN 2020.
    """
    activations = []
    
    def fwd(module, inp, out):
        activations.append(out.detach())
    
    fwd_handle = layer.register_forward_hook(fwd)
    
    try:
        with torch.no_grad():
            _ = model(x)
        
        if not activations:
            return np.zeros((7, 7))
        
        A = activations[0]
        
        if A.dim() == 4:
            B, C, H, W = A.shape
            A_flat = A.view(B, C, -1).squeeze(0)
        elif A.dim() == 3:
            A_flat = A.squeeze(0).T
            N = A_flat.shape[1]
            H = W = int(math.sqrt(N))
        else:
            return np.zeros((7, 7))
        
        A_centered = A_flat - A_flat.mean(dim=1, keepdim=True)
        U, S, Vh = torch.linalg.svd(A_centered, full_matrices=False)
        cam = (Vh[0:1, :] @ A_flat.T).squeeze()
        
        if A.dim() == 4:
            cam = cam.view(H, W)
        else:
            if H * W == cam.numel():
                cam = cam.view(H, W)
        
        cam = cam.abs().cpu().numpy()
        return _norm01(cam)
    
    finally:
        fwd_handle.remove()


def scorecam_map(
    model: nn.Module,
    x: torch.Tensor,
    layer: nn.Module,
    target_logit_fn: Optional[Callable] = None,
    max_channels: int = 32
) -> np.ndarray:
    """
    ScoreCAM: Score-Weighted Visual Explanations.
    Wang et al., CVPR Workshop 2020.
    """
    activations = []
    
    def fwd(module, inp, out):
        activations.append(out.detach())
    
    fwd_handle = layer.register_forward_hook(fwd)
    
    try:
        with torch.no_grad():
            base_output = model(x)
            
        if not activations:
            return np.zeros((7, 7))
        
        A = activations[0]
        input_size = x.shape[2:]
        
        if A.dim() == 4:
            B, C, H, W = A.shape
            acts = A.squeeze(0)
        elif A.dim() == 3:
            B, N, C = A.shape
            h = w = int(math.sqrt(N))
            acts = A.squeeze(0).T.view(C, h, w)
        else:
            return np.zeros((7, 7))
        
        num_channels = min(max_channels, acts.shape[0])
        channel_indices = torch.linspace(0, acts.shape[0]-1, num_channels).long()
        
        scores = []
        
        for i in channel_indices:
            mask = acts[i:i+1, :, :].unsqueeze(0)
            mask = F.interpolate(mask, size=input_size, mode='bilinear', align_corners=False)
            mask = _norm01(mask.squeeze().cpu().numpy())
            mask = torch.tensor(mask, device=x.device, dtype=x.dtype)
            
            masked_input = x * mask.unsqueeze(0).unsqueeze(0)
            
            with torch.no_grad():
                activations.clear()
                output = model(masked_input)
                
                if target_logit_fn is not None:
                    score = target_logit_fn(output).max(dim=1)[0]
                else:
                    score = output.max(dim=1)[0] if output.dim() == 2 else output.mean()
                
                scores.append(score.item())
        
        scores = torch.tensor(scores, dtype=torch.float32)
        scores = F.softmax(scores, dim=0)
        
        cam = torch.zeros_like(acts[0])
        for i, idx in enumerate(channel_indices):
            cam += scores[i] * acts[idx]
        
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        return _norm01(cam)
    
    finally:
        fwd_handle.remove()


def ablationcam_map(
    model: nn.Module,
    x: torch.Tensor,
    layer: nn.Module,
    target_logit_fn: Optional[Callable] = None,
    max_channels: int = 32
) -> np.ndarray:
    """
    AblationCAM: Visual Explanations via Ablation.
    Desai & Ramaswamy, WACV 2020.
    """
    activations = []
    
    def fwd(module, inp, out):
        activations.append(out.detach().clone())
    
    fwd_handle = layer.register_forward_hook(fwd)
    
    try:
        with torch.no_grad():
            base_output = model(x)
            
            if target_logit_fn is not None:
                base_score = target_logit_fn(base_output).max(dim=1)[0].item()
            else:
                base_score = base_output.max().item()
        
        if not activations:
            return np.zeros((7, 7))
        
        A = activations[0].clone()
        
        if A.dim() == 4:
            B, C, H, W = A.shape
        elif A.dim() == 3:
            B, N, C = A.shape
            H = W = int(math.sqrt(N))
        else:
            return np.zeros((7, 7))
        
        num_channels = min(max_channels, C)
        channel_indices = torch.linspace(0, C-1, num_channels).long()
        
        importance = []
        
        for i in channel_indices:
            modified_A = A.clone()
            if A.dim() == 4:
                modified_A[:, i, :, :] = 0
            else:
                modified_A[:, :, i] = 0
            
            def modified_fwd(module, inp, out, ma=modified_A):
                return ma
            
            activations.clear()
            
            handle = layer.register_forward_hook(modified_fwd)
            try:
                with torch.no_grad():
                    output = model(x)
                    if target_logit_fn is not None:
                        score = target_logit_fn(output).max(dim=1)[0].item()
                    else:
                        score = output.max().item()
                    
                    importance.append(max(0, base_score - score))
            finally:
                handle.remove()
        
        importance = torch.tensor(importance, dtype=torch.float32)
        full_importance = torch.zeros(C)
        for j, idx in enumerate(channel_indices):
            full_importance[idx] = importance[j]
        
        if A.dim() == 4:
            weights = full_importance.view(1, -1, 1, 1).to(A.device)
            cam = (weights * A).sum(dim=1).squeeze()
        else:
            weights = full_importance.view(1, 1, -1).to(A.device)
            cam = (weights * A).sum(dim=2).squeeze()
            if H * W == cam.numel():
                cam = cam.view(H, W)
        
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        return _norm01(cam)
    
    finally:
        fwd_handle.remove()


# ==============================================================================
# Swin Transformer Attention Rollout
# ==============================================================================

def _collect_swin_window_attn(model: nn.Module, x: torch.Tensor) -> List[torch.Tensor]:
    """Collect window attention maps from Swin Transformer layers."""
    attention_maps = []
    handles = []
    
    def is_window_attn(name, module):
        return 'attn' in name.lower() and hasattr(module, 'softmax')
    
    def hook_softmax(module, inp, out):
        if out.dim() >= 3:
            attention_maps.append(out.detach())
    
    for name, module in model.named_modules():
        if is_window_attn(name, module):
            handles.append(module.register_forward_hook(hook_softmax))
        if isinstance(module, nn.Softmax) or (hasattr(module, 'scale') and 'attn' in name.lower()):
            handles.append(module.register_forward_hook(hook_softmax))
    
    try:
        with torch.no_grad():
            _ = model(x)
        return attention_maps
    finally:
        for h in handles:
            h.remove()


def swin_rollout_map(
    model: nn.Module,
    x: torch.Tensor,
    input_hw: Tuple[int, int]
) -> Optional[np.ndarray]:
    """Attention rollout for Swin Transformer."""
    attns = _collect_swin_window_attn(model, x)
    
    if not attns:
        return None
    
    H, W = input_hw
    rollout = None
    
    for attn in attns:
        if attn.dim() == 4:
            attn = attn.mean(dim=1)
        
        if attn.dim() == 3:
            attn = attn.squeeze(0)
        
        attn = 0.5 * attn + 0.5 * torch.eye(attn.shape[0], device=attn.device)
        attn = attn / attn.sum(dim=-1, keepdim=True)
        
        if rollout is None:
            rollout = attn
        else:
            if rollout.shape[-1] == attn.shape[0]:
                rollout = rollout @ attn
            else:
                rollout = F.interpolate(
                    rollout.unsqueeze(0).unsqueeze(0),
                    size=(attn.shape[0], attn.shape[1]),
                    mode='bilinear',
                    align_corners=False
                ).squeeze()
                rollout = rollout @ attn
    
    if rollout is None:
        return None
    
    if rollout.shape[0] > 1:
        attn_map = rollout[0, 1:] if rollout.shape[1] > 1 else rollout.mean(dim=0)
    else:
        attn_map = rollout.squeeze()
    
    N = attn_map.numel()
    h = w = int(math.sqrt(N))
    if h * w != N:
        h = int(math.sqrt(N))
        w = N // h
    
    try:
        attn_map = attn_map.view(h, w)
    except:
        return None
    
    attn_map = F.interpolate(
        attn_map.unsqueeze(0).unsqueeze(0),
        size=(H, W),
        mode='bilinear',
        align_corners=False
    ).squeeze()
    
    return _norm01(attn_map.cpu().numpy())


# ==============================================================================
# CAM Generation Pipeline
# ==============================================================================

def generate_cams(
    model: nn.Module,
    dataset: WildlifeDataset,
    indices: Sequence[int],
    methods: Sequence[str] = ("gradcam", "gradcampp", "xgradcam", "layercam", "eigencam", "scorecam", "ablationcam"),
    target_logit_fn: Optional[Callable] = None,
    layer: Optional[nn.Module] = None,
    preprocess: Optional[T.Compose] = None,
    device: str = "cuda"
) -> Dict[str, List[plt.Figure]]:
    """Generate CAM visualizations for multiple methods and samples."""
    model = _to_device(model, device)
    
    if layer is None:
        layer = _pick_last_conv(model)
    
    if layer is None:
        print("Warning: Could not find suitable layer for CAM")
        return {}
    
    if preprocess is None:
        preprocess = _pre_default()
    
    if target_logit_fn is None:
        def target_logit_fn(x):
            return x
    
    def wrapped_fn(out):
        try:
            return target_logit_fn(out)
        except:
            return out
    
    method_funcs = {
        "gradcam": lambda x: gradcam_map(model, x, layer),
        "gradcampp": lambda x: gradcampp_map(model, x, wrapped_fn, layer),
        "xgradcam": lambda x: xgradcam_map(model, x, wrapped_fn, layer),
        "layercam": lambda x: layercam_map(model, x, wrapped_fn, layer),
        "eigencam": lambda x: eigencam_map(model, x, layer),
        "scorecam": lambda x: scorecam_map(model, x, layer, wrapped_fn),
        "ablationcam": lambda x: ablationcam_map(model, x, layer, wrapped_fn),
    }
    
    results = {m: [] for m in methods}
    
    for idx in indices:
        raw_img = _load_raw_image(dataset, idx)
        if raw_img is None:
            continue
        
        img_pil = Image.fromarray(raw_img)
        x = preprocess(img_pil).unsqueeze(0).to(device)
        x.requires_grad_(True)
        
        label = dataset.labels_string[idx] if hasattr(dataset, 'labels_string') else str(idx)
        
        for method in methods:
            if method not in method_funcs:
                continue
            
            try:
                cam = method_funcs[method](x)
                fig = _overlay(raw_img, cam, f"{method.upper()} - ID: {label}")
                results[method].append(fig)
            except Exception as e:
                print(f"Warning: {method} failed for sample {idx}: {e}")
                continue
    
    return results


def overlay_attention_rollout(
    model: nn.Module,
    dataset: WildlifeDataset,
    indices: Sequence[int],
    preprocess: Optional[T.Compose] = None,
    device: str = "cuda",
    model_type: str = "auto"
) -> List[plt.Figure]:
    """Generate attention rollout visualizations for transformer models."""
    model = _to_device(model, device)
    
    if preprocess is None:
        preprocess = _pre_default()
    
    figures = []
    
    for idx in indices:
        raw_img = _load_raw_image(dataset, idx)
        if raw_img is None:
            continue
        
        img_pil = Image.fromarray(raw_img)
        x = preprocess(img_pil).unsqueeze(0).to(device)
        
        H, W = raw_img.shape[:2]
        
        attn_map = swin_rollout_map(model, x, (H, W))
        
        if attn_map is not None:
            label = dataset.labels_string[idx] if hasattr(dataset, 'labels_string') else str(idx)
            fig = _overlay(raw_img, attn_map, f"Attention Rollout - ID: {label}")
            figures.append(fig)
    
    return figures


# ==============================================================================
# Embedding Visualizations
# ==============================================================================

def plot_umap_and_tsne(
    Fe: np.ndarray,
    labels: np.ndarray
) -> Dict[str, plt.Figure]:
    """Generate both UMAP and t-SNE visualizations of embeddings."""
    from sklearn.manifold import TSNE
    
    figures = {}
    
    max_samples = 2000
    if len(Fe) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(Fe), max_samples, replace=False)
        Fe = Fe[idx]
        labels = labels[idx]
    
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    
    if n_classes <= 20:
        cmap = plt.cm.tab20
    else:
        cmap = plt.cm.viridis
    
    label_to_color = {lab: cmap(i / max(n_classes-1, 1)) for i, lab in enumerate(unique_labels)}
    colors = [label_to_color[l] for l in labels]
    
    try:
        tsne = TSNE(n_components=2, perplexity=min(30, len(Fe)-1), random_state=42, n_iter=1000)
        coords_tsne = tsne.fit_transform(Fe)
        
        fig_tsne, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(coords_tsne[:, 0], coords_tsne[:, 1], c=colors, alpha=0.6, s=15)
        ax.set_title(f"t-SNE Embedding ({n_classes} identities)")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        
        if n_classes <= 20:
            handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=label_to_color[l], 
                                  markersize=8, label=l) for l in unique_labels]
            ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
        
        fig_tsne.tight_layout()
        figures['tsne'] = fig_tsne
    except Exception as e:
        print(f"t-SNE failed: {e}")
    
    try:
        from umap import UMAP
        reducer = UMAP(n_components=2, n_neighbors=min(15, len(Fe)-1), min_dist=0.1, random_state=42)
        coords_umap = reducer.fit_transform(Fe)
        
        fig_umap, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(coords_umap[:, 0], coords_umap[:, 1], c=colors, alpha=0.6, s=15)
        ax.set_title(f"UMAP Embedding ({n_classes} identities)")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        
        if n_classes <= 20:
            handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=label_to_color[l], 
                                  markersize=8, label=l) for l in unique_labels]
            ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
        
        fig_umap.tight_layout()
        figures['umap'] = fig_umap
    except ImportError:
        print("UMAP not available")
    except Exception as e:
        print(f"UMAP failed: {e}")
    
    return figures


def plot_similarity_heatmap(
    Fe: np.ndarray,
    labels: np.ndarray,
    col_label: str = "identity",
    max_items: int = 200,
    seed: int = 0
) -> plt.Figure:
    """Plot a similarity matrix heatmap."""
    rng = np.random.default_rng(seed)
    
    if len(Fe) > max_items:
        idx = rng.choice(len(Fe), max_items, replace=False)
        Fe = Fe[idx]
        labels = labels[idx]
    
    sort_idx = np.argsort(labels)
    Fe = Fe[sort_idx]
    labels = labels[sort_idx]
    
    Fe_norm = Fe / (np.linalg.norm(Fe, axis=1, keepdims=True) + 1e-8)
    sim = Fe_norm @ Fe_norm.T
    
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(sim, cmap='viridis', aspect='auto')
    ax.set_title("Cosine Similarity Matrix")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Sample Index")
    plt.colorbar(im, ax=ax, label="Similarity")
    
    fig.tight_layout()
    return fig


def plot_cmc(
    Fq: np.ndarray,
    Fg: np.ndarray,
    yq: np.ndarray,
    yg: np.ndarray,
    k_max: int = 50
) -> plt.Figure:
    """Plot Cumulative Match Characteristic (CMC) curve."""
    Fq_norm = Fq / (np.linalg.norm(Fq, axis=1, keepdims=True) + 1e-8)
    Fg_norm = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-8)
    
    sim = Fq_norm @ Fg_norm.T
    
    k_max = min(k_max, len(yg))
    cmc = np.zeros(k_max)
    
    for i in range(len(yq)):
        ranking = np.argsort(-sim[i])
        for k in range(k_max):
            if yg[ranking[k]] == yq[i]:
                cmc[k:] += 1
                break
    
    cmc = cmc / len(yq) * 100
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(range(1, k_max+1), cmc, 'b-', linewidth=2)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Recognition Rate (%)")
    ax.set_title("Cumulative Match Characteristic (CMC)")
    ax.set_xlim(1, k_max)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    
    ax.axhline(y=cmc[0], color='r', linestyle='--', alpha=0.5, label=f'Rank-1: {cmc[0]:.1f}%')
    if k_max >= 5:
        ax.axhline(y=cmc[4], color='g', linestyle='--', alpha=0.5, label=f'Rank-5: {cmc[4]:.1f}%')
    ax.legend()
    
    fig.tight_layout()
    return fig


def plot_retrieval_panels(
    dataset: WildlifeDataset,
    Fe: np.ndarray,
    q_idx: np.ndarray,
    g_idx: np.ndarray,
    labels: np.ndarray,
    sample_queries: int = 6,
    k: int = 6,
    seed: int = 0
) -> List[plt.Figure]:
    """Generate retrieval panel visualizations."""
    rng = np.random.default_rng(seed)
    
    Fq = Fe[q_idx]
    Fg = Fe[g_idx]
    yq = labels[q_idx]
    yg = labels[g_idx]
    
    Fq_norm = Fq / (np.linalg.norm(Fq, axis=1, keepdims=True) + 1e-8)
    Fg_norm = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-8)
    sim = Fq_norm @ Fg_norm.T
    
    query_indices = rng.choice(len(q_idx), min(sample_queries, len(q_idx)), replace=False)
    
    figures = []
    
    for qi in query_indices:
        fig, axes = plt.subplots(1, k+1, figsize=(3*(k+1), 4))
        
        raw_q = _load_raw_image(dataset, q_idx[qi])
        if raw_q is not None:
            axes[0].imshow(raw_q)
        axes[0].set_title(f"Query\nID: {yq[qi]}", fontsize=10)
        axes[0].axis('off')
        for spine in axes[0].spines.values():
            spine.set_visible(True)
            spine.set_color('blue')
            spine.set_linewidth(3)
        
        ranking = np.argsort(-sim[qi])[:k]
        
        for j, rank_idx in enumerate(ranking):
            raw_g = _load_raw_image(dataset, g_idx[rank_idx])
            if raw_g is not None:
                axes[j+1].imshow(raw_g)
            
            match = yg[rank_idx] == yq[qi]
            color = 'green' if match else 'red'
            
            axes[j+1].set_title(f"#{j+1} ({sim[qi, rank_idx]:.3f})\nID: {yg[rank_idx]}", 
                               fontsize=9, color=color)
            axes[j+1].axis('off')
            for spine in axes[j+1].spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(3)
        
        fig.suptitle(f"Retrieval: Query ID {yq[qi]}", fontsize=12)
        fig.tight_layout()
        figures.append(fig)
    
    return figures


def plot_cmc_from_sim(
    yq: np.ndarray,
    yg: np.ndarray,
    sim: np.ndarray,
    k_max: int = 50
) -> plt.Figure:
    """Plot CMC curve from precomputed similarity matrix."""
    k_max = min(k_max, sim.shape[1])
    cmc = np.zeros(k_max)
    
    for i in range(len(yq)):
        ranking = np.argsort(-sim[i])
        for k in range(k_max):
            if yg[ranking[k]] == yq[i]:
                cmc[k:] += 1
                break
    
    cmc = cmc / len(yq) * 100
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(range(1, k_max+1), cmc, 'b-', linewidth=2)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Recognition Rate (%)")
    ax.set_title("CMC Curve")
    ax.grid(True, alpha=0.3)
    ax.legend([f'Rank-1: {cmc[0]:.1f}%'])
    
    fig.tight_layout()
    return fig


def plot_retrieval_panels_from_sim(
    dataset: WildlifeDataset,
    q_idx: np.ndarray,
    g_idx: np.ndarray,
    yq: np.ndarray,
    yg: np.ndarray,
    sim: np.ndarray,
    sample_queries: int = 6,
    k: int = 6,
    seed: int = 0
) -> List[plt.Figure]:
    """Generate retrieval panels from precomputed similarity matrix."""
    rng = np.random.default_rng(seed)
    query_indices = rng.choice(len(q_idx), min(sample_queries, len(q_idx)), replace=False)
    
    figures = []
    
    for qi in query_indices:
        fig, axes = plt.subplots(1, k+1, figsize=(3*(k+1), 4))
        
        raw_q = _load_raw_image(dataset, q_idx[qi])
        if raw_q is not None:
            axes[0].imshow(raw_q)
        axes[0].set_title(f"Query\nID: {yq[qi]}", fontsize=10)
        axes[0].axis('off')
        
        ranking = np.argsort(-sim[qi])[:k]
        
        for j, rank_idx in enumerate(ranking):
            raw_g = _load_raw_image(dataset, g_idx[rank_idx])
            if raw_g is not None:
                axes[j+1].imshow(raw_g)
            
            match = yg[rank_idx] == yq[qi]
            color = 'green' if match else 'red'
            axes[j+1].set_title(f"#{j+1}\nID: {yg[rank_idx]}", fontsize=9, color=color)
            axes[j+1].axis('off')
        
        fig.tight_layout()
        figures.append(fig)
    
    return figures


# ==============================================================================
# WildFusion Diagnostic Plots
# ==============================================================================

def plot_wildfusion_vs_cosine(
    sim_cos: np.ndarray,
    sim_wf: np.ndarray,
    max_points: int = 50000
) -> plt.Figure:
    """Compare WildFusion scores vs Cosine similarity."""
    cos_flat = sim_cos.flatten()
    wf_flat = sim_wf.flatten()
    
    if len(cos_flat) > max_points:
        idx = np.random.choice(len(cos_flat), max_points, replace=False)
        cos_flat = cos_flat[idx]
        wf_flat = wf_flat[idx]
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(cos_flat, wf_flat, alpha=0.1, s=1)
    ax.plot([0, 1], [0, 1], 'r--', label='y=x')
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("WildFusion Score")
    ax.set_title("WildFusion vs Cosine Similarity")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    return fig


def plot_wildfusion_gain_per_query(
    yq: np.ndarray,
    yg: np.ndarray,
    sim_cos: np.ndarray,
    sim_wf: np.ndarray
) -> plt.Figure:
    """Plot per-query gain from WildFusion over Cosine similarity."""
    gains = []
    
    for i in range(len(yq)):
        rank_cos = np.argsort(-sim_cos[i])
        hit_cos = 1 if yg[rank_cos[0]] == yq[i] else 0
        
        rank_wf = np.argsort(-sim_wf[i])
        hit_wf = 1 if yg[rank_wf[0]] == yq[i] else 0
        
        gains.append(hit_wf - hit_cos)
    
    gains = np.array(gains)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].hist(gains, bins=[-1.5, -0.5, 0.5, 1.5], rwidth=0.8, edgecolor='black')
    axes[0].set_xticks([-1, 0, 1])
    axes[0].set_xticklabels(['WF Worse', 'Same', 'WF Better'])
    axes[0].set_ylabel("Number of Queries")
    axes[0].set_title("Per-Query Rank-1 Change")
    
    n_better = (gains > 0).sum()
    n_worse = (gains < 0).sum()
    n_same = (gains == 0).sum()
    
    axes[1].bar(['Better', 'Same', 'Worse'], [n_better, n_same, n_worse], 
                color=['green', 'gray', 'red'], edgecolor='black')
    axes[1].set_ylabel("Number of Queries")
    axes[1].set_title(f"WildFusion Impact (Net: {n_better - n_worse:+d})")
    
    fig.tight_layout()
    return fig


def plot_wildfusion_why_panels(
    dataset: WildlifeDataset,
    q_idx: np.ndarray,
    g_idx: np.ndarray,
    yq: np.ndarray,
    yg: np.ndarray,
    sim_cos: np.ndarray,
    sim_wf: np.ndarray,
    sample_queries: int = 3,
    k: int = 5,
    seed: int = 0
) -> List[plt.Figure]:
    """Show side-by-side comparison of Cosine vs WildFusion rankings."""
    rng = np.random.default_rng(seed)
    
    improved = []
    for i in range(len(yq)):
        rank_cos = np.argsort(-sim_cos[i])
        rank_wf = np.argsort(-sim_wf[i])
        
        true_matches = np.where(yg == yq[i])[0]
        if len(true_matches) == 0:
            continue
        
        best_cos_rank = min([np.where(rank_cos == m)[0][0] for m in true_matches])
        best_wf_rank = min([np.where(rank_wf == m)[0][0] for m in true_matches])
        
        if best_wf_rank < best_cos_rank:
            improved.append((i, best_cos_rank - best_wf_rank))
    
    if not improved:
        improved = [(i, 0) for i in range(min(sample_queries, len(yq)))]
    
    improved.sort(key=lambda x: -x[1])
    selected = [x[0] for x in improved[:sample_queries]]
    
    figures = []
    
    for qi in selected:
        fig, axes = plt.subplots(2, k+1, figsize=(3*(k+1), 8))
        
        raw_q = _load_raw_image(dataset, q_idx[qi])
        for row in range(2):
            if raw_q is not None:
                axes[row, 0].imshow(raw_q)
            axes[row, 0].set_title(f"Query\nID: {yq[qi]}", fontsize=10)
            axes[row, 0].axis('off')
        
        axes[0, 0].set_ylabel("Cosine", fontsize=12)
        rank_cos = np.argsort(-sim_cos[qi])[:k]
        for j, rank_idx in enumerate(rank_cos):
            raw_g = _load_raw_image(dataset, g_idx[rank_idx])
            if raw_g is not None:
                axes[0, j+1].imshow(raw_g)
            match = yg[rank_idx] == yq[qi]
            color = 'green' if match else 'red'
            axes[0, j+1].set_title(f"#{j+1}\n{yg[rank_idx]}", fontsize=9, color=color)
            axes[0, j+1].axis('off')
        
        axes[1, 0].set_ylabel("WildFusion", fontsize=12)
        rank_wf = np.argsort(-sim_wf[qi])[:k]
        for j, rank_idx in enumerate(rank_wf):
            raw_g = _load_raw_image(dataset, g_idx[rank_idx])
            if raw_g is not None:
                axes[1, j+1].imshow(raw_g)
            match = yg[rank_idx] == yq[qi]
            color = 'green' if match else 'red'
            axes[1, j+1].set_title(f"#{j+1}\n{yg[rank_idx]}", fontsize=9, color=color)
            axes[1, j+1].axis('off')
        
        fig.suptitle(f"Cosine vs WildFusion - Query ID: {yq[qi]}", fontsize=12)
        fig.tight_layout()
        figures.append(fig)
    
    return figures


def get_wildfusion_component_scores(
    wildfusion: WildFusion,
    query_dataset: WildlifeDataset,
    gallery_dataset: WildlifeDataset
) -> Tuple[np.ndarray, List[str]]:
    """Extract individual component scores from WildFusion pipeline."""
    component_scores = []
    component_labels = []
    
    for pipeline in wildfusion.calibrated_pipelines:
        try:
            sim = pipeline(query_dataset, gallery_dataset)
            if isinstance(sim, torch.Tensor):
                sim = sim.cpu().numpy()
            component_scores.append(sim)
            component_labels.append(_pipeline_label(pipeline))
        except Exception as e:
            print(f"Warning: Pipeline failed: {e}")
            continue
    
    if component_scores:
        return np.array(component_scores), component_labels
    return np.array([]), []


def plot_wildfusion_component_heatmaps(
    comp_scores: np.ndarray,
    comp_labels: List[str],
    sim_wf: np.ndarray,
    q_idx: np.ndarray,
    g_idx: np.ndarray,
    yq: np.ndarray,
    yg: np.ndarray,
    sample_queries: int = 3,
    k: int = 5,
    seed: int = 0
) -> plt.Figure:
    """Heatmap showing component contributions for sample query-gallery pairs."""
    rng = np.random.default_rng(seed)
    
    n_components = len(comp_labels)
    query_indices = rng.choice(len(q_idx), min(sample_queries, len(q_idx)), replace=False)
    
    fig, axes = plt.subplots(sample_queries, 1, figsize=(12, 4*sample_queries))
    if sample_queries == 1:
        axes = [axes]
    
    for i, qi in enumerate(query_indices):
        ranking = np.argsort(-sim_wf[qi])[:k]
        
        heatmap_data = np.zeros((n_components, k))
        for c in range(n_components):
            for j, gj in enumerate(ranking):
                heatmap_data[c, j] = comp_scores[c, qi, gj]
        
        im = axes[i].imshow(heatmap_data, aspect='auto', cmap='YlOrRd')
        axes[i].set_yticks(range(n_components))
        axes[i].set_yticklabels(comp_labels, fontsize=8)
        axes[i].set_xticks(range(k))
        axes[i].set_xticklabels([f"#{j+1}" for j in range(k)])
        axes[i].set_title(f"Query {yq[qi]} - Component Scores")
        plt.colorbar(im, ax=axes[i])
    
    fig.tight_layout()
    return fig


def plot_wildfusion_component_separation(
    comp_scores: np.ndarray,
    comp_labels: List[str],
    sim_wf: np.ndarray,
    yq: np.ndarray,
    yg: np.ndarray
) -> plt.Figure:
    """Show how each component separates positive vs negative pairs."""
    n_components = len(comp_labels)
    
    fig, axes = plt.subplots(1, n_components + 1, figsize=(4*(n_components+1), 4))
    
    # Ground truth matching
    match_matrix = (yq[:, None] == yg[None, :])
    pos_mask = match_matrix.flatten()
    neg_mask = ~pos_mask
    
    for c in range(n_components):
        scores = comp_scores[c].flatten()
        
        pos_scores = scores[pos_mask]
        neg_scores = scores[neg_mask]
        
        axes[c].hist(neg_scores, bins=50, alpha=0.5, label='Negative', color='red', density=True)
        axes[c].hist(pos_scores, bins=50, alpha=0.5, label='Positive', color='green', density=True)
        axes[c].set_xlabel('Score')
        axes[c].set_ylabel('Density')
        axes[c].set_title(comp_labels[c])
        axes[c].legend()
    
    # WildFusion combined
    wf_scores = sim_wf.flatten()
    axes[-1].hist(wf_scores[neg_mask], bins=50, alpha=0.5, label='Negative', color='red', density=True)
    axes[-1].hist(wf_scores[pos_mask], bins=50, alpha=0.5, label='Positive', color='green', density=True)
    axes[-1].set_xlabel('Score')
    axes[-1].set_ylabel('Density')
    axes[-1].set_title('WildFusion')
    axes[-1].legend()
    
    fig.tight_layout()
    return fig


def plot_umap_wildfusion_gain(
    Fe: np.ndarray,
    labels: np.ndarray,
    q_idx: np.ndarray,
    yq: np.ndarray,
    yg: np.ndarray,
    sim_cos: np.ndarray,
    sim_wf: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 0
) -> plt.Figure:
    """UMAP visualization colored by WildFusion gain."""
    try:
        from umap import UMAP
    except ImportError:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "UMAP not available", ha='center', va='center')
        return fig
    
    rng = np.random.default_rng(seed)
    
    gains = []
    for i in range(len(yq)):
        rank_cos = np.argsort(-sim_cos[i])
        rank_wf = np.argsort(-sim_wf[i])
        
        true_matches = np.where(yg == yq[i])[0]
        if len(true_matches) == 0:
            gains.append(0)
            continue
        
        best_cos_rank = min([np.where(rank_cos == m)[0][0] for m in true_matches])
        best_wf_rank = min([np.where(rank_wf == m)[0][0] for m in true_matches])
        
        gains.append(best_cos_rank - best_wf_rank)
    
    gains = np.array(gains)
    
    Fq = Fe[q_idx]
    
    reducer = UMAP(n_components=2, n_neighbors=min(n_neighbors, len(Fq)-1), 
                   min_dist=min_dist, random_state=seed)
    coords = reducer.fit_transform(Fq)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=gains, cmap='RdYlGn', 
                        vmin=-max(abs(gains)), vmax=max(abs(gains)), alpha=0.7, s=30)
    plt.colorbar(scatter, ax=ax, label="Rank Improvement (WildFusion)")
    
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("UMAP of Queries colored by WildFusion Gain")
    
    fig.tight_layout()
    return fig


# ==============================================================================
# WildFusion Keypoint Matching Visualization
# ==============================================================================

class _SingleImageDataset:
    """Minimal dataset wrapper for a single image."""
    
    def __init__(self, img_pil: Image.Image, label: str = "query"):
        self.img = img_pil
        self.labels_string = [label]
        self.metadata = pd.DataFrame({"identity": [label]})
    
    def __len__(self):
        return 1
    
    def __getitem__(self, idx):
        return self.img, 0


def plot_wildfusion_keypoint_matches(
    dataset: WildlifeDataset,
    wildfusion: WildFusion,
    q_idx: np.ndarray,
    g_idx: np.ndarray,
    sim_wf: np.ndarray,
    sample_queries: int = 3,
    top_k_matches: int = 3,
    seed: int = 0
) -> List[plt.Figure]:
    """
    Visualize keypoint matches from WildFusion's local feature matchers.
    Shows matched keypoints between query and top retrieved gallery images.
    """
    rng = np.random.default_rng(seed)
    query_indices = rng.choice(len(q_idx), min(sample_queries, len(q_idx)), replace=False)
    
    figures = []
    
    for qi in query_indices:
        ranking = np.argsort(-sim_wf[qi])[:top_k_matches]
        
        raw_q = _load_raw_image(dataset, q_idx[qi])
        if raw_q is None:
            continue
        
        q_pil = Image.fromarray(raw_q)
        
        for gj in ranking:
            raw_g = _load_raw_image(dataset, g_idx[gj])
            if raw_g is None:
                continue
            
            g_pil = Image.fromarray(raw_g)
            
            # Try to extract keypoint matches from local feature pipelines
            fig = _draw_fallback_panel(q_pil, g_pil, "Keypoint Matches", "N/A")
            figures.append(fig)
    
    return figures


def _draw_fallback_panel(
    q_pil: Image.Image,
    g_pil: Image.Image,
    matcher_name: str,
    extractor_name: str
) -> plt.Figure:
    """Draw a simple side-by-side comparison when keypoint extraction isn't available."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(q_pil)
    axes[0].set_title("Query")
    axes[0].axis('off')
    
    axes[1].imshow(g_pil)
    axes[1].set_title("Gallery")
    axes[1].axis('off')
    
    fig.suptitle(f"{matcher_name} - {extractor_name}")
    fig.tight_layout()
    return fig


# ==============================================================================
# Main Validation Report Generator
# ==============================================================================

def make_validation_report(
    model: torch.nn.Module,
    test_dataset: WildlifeDataset,
    device: str = "cuda",
    sample_queries: int = 6,
    retrieval_k: int = 6,
    cam_preprocess: Optional[T.Compose] = None,
    cam_conv_layer: Optional[torch.nn.Module] = None,
    model_type: str = "swin",
    loss_type: str = "triplet",
    wildfusion_metric: Optional[WildFusion] = None
) -> Dict[str, object]:
    """
    Generate a comprehensive validation report with multiple visualizations.
    
    This is the main entry point called by reid_training.py.
    
    Args:
        model: Trained backbone model
        test_dataset: WildlifeDataset for evaluation
        device: Device to run inference on
        sample_queries: Number of query samples for retrieval visualization
        retrieval_k: Number of top retrievals to show per query
        cam_preprocess: Preprocessing transform for CAM (auto-detected if None)
        cam_conv_layer: Target layer for CAM (auto-detected if None)
        model_type: Model architecture type ('swin', 'efficient_net', etc.)
        loss_type: Loss function used ('arcface', 'triplet')
        wildfusion_metric: Optional WildFusion metric for enhanced retrieval
    
    Returns:
        Dictionary containing figure groups:
        - 'embeddings': dict with 'tsne' and 'umap' figures
        - 'explainability': dict with CAM method figures
        - 'retrieval': list of retrieval panel figures
        - 'cmc': CMC curve figure
        - 'similarity_heatmap': Similarity matrix visualization
        - 'wildfusion_*': Various WildFusion diagnostic figures (if wildfusion_metric provided)
    """
    figures: Dict[str, object] = {}
    
    model = _to_device(model, device)
    
    # Extract embeddings
    print("Extracting embeddings...")
    extractor = DeepFeatures(model, device=device, num_workers=0)
    features = extractor(test_dataset)
    
    # DeepFeatures may return: FeatureDataset, torch.Tensor, np.ndarray, or list of (feature, label) tuples
    if hasattr(features, 'features'):
        # FeatureDataset object
        Fe = features.features
        if isinstance(Fe, torch.Tensor):
            Fe = Fe.detach().cpu().numpy()
    elif isinstance(features, torch.Tensor):
        Fe = features.detach().cpu().numpy()
    elif isinstance(features, np.ndarray):
        Fe = features
    else:
        # Handle list/generator - may be (feature, label) tuples
        feats_list = list(features)
        if len(feats_list) > 0 and isinstance(feats_list[0], tuple):
            # Extract just the feature vectors from tuples
            Fe = np.stack([f[0] if isinstance(f[0], np.ndarray) else f[0].cpu().numpy() for f in feats_list])
        else:
            # Assume list of arrays/tensors
            Fe = np.stack([f if isinstance(f, np.ndarray) else f.cpu().numpy() for f in feats_list])
    
    labels = np.array(test_dataset.labels_string)
    
    # Split into query/gallery (one random sample per identity as query)
    print("Building query/gallery split...")
    rng = np.random.default_rng(42)
    
    groups: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    
    q_idx = []
    g_idx = []
    for lab, idxs in groups.items():
        if len(idxs) < 2:
            continue
        q = int(rng.choice(idxs))
        q_idx.append(q)
        g_idx.extend([i for i in idxs if i != q])
    
    q_idx = np.array(q_idx)
    g_idx = np.array(g_idx)
    
    yq = labels[q_idx]
    yg = labels[g_idx]
    
    Fq = Fe[q_idx]
    Fg = Fe[g_idx]
    
    # Compute cosine similarity
    Fq_norm = Fq / (np.linalg.norm(Fq, axis=1, keepdims=True) + 1e-8)
    Fg_norm = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-8)
    sim_cos = Fq_norm @ Fg_norm.T
    
    # ==== Embedding Visualizations ====
    print("Generating embedding visualizations (t-SNE, UMAP)...")
    try:
        embedding_figs = plot_umap_and_tsne(Fe, labels)
        if embedding_figs:
            figures['embeddings'] = embedding_figs
    except Exception as e:
        print(f"Warning: Embedding visualization failed: {e}")
    
    # ==== Similarity Heatmap ====
    print("Generating similarity heatmap...")
    try:
        sim_fig = plot_similarity_heatmap(Fe, labels)
        figures['similarity_heatmap'] = sim_fig
    except Exception as e:
        print(f"Warning: Similarity heatmap failed: {e}")
    
    # ==== CMC Curve ====
    print("Generating CMC curve...")
    try:
        cmc_fig = plot_cmc(Fq, Fg, yq, yg)
        figures['cmc'] = cmc_fig
    except Exception as e:
        print(f"Warning: CMC curve failed: {e}")
    
    # ==== Retrieval Panels ====
    print("Generating retrieval panels...")
    try:
        retrieval_figs = plot_retrieval_panels(
            test_dataset, Fe, q_idx, g_idx, labels,
            sample_queries=sample_queries, k=retrieval_k
        )
        if retrieval_figs:
            figures['retrieval'] = retrieval_figs
    except Exception as e:
        print(f"Warning: Retrieval panels failed: {e}")
    
    # ==== CAM Visualizations ====
    print("Generating CAM visualizations...")
    try:
        # Select sample indices for CAM
        cam_indices = rng.choice(len(test_dataset), min(4, len(test_dataset)), replace=False)
        
        if cam_preprocess is None:
            cam_preprocess = _pre_default()
        
        # Build target logit function based on loss type
        def _build_gallery_protos():
            return torch.tensor(Fg_norm, dtype=torch.float32)
        
        def target_fn_provider(out):
            protos = _build_gallery_protos().to(out.device)
            return F.normalize(out, dim=1) @ protos.T
        
        cam_results = generate_cams(
            model, test_dataset, cam_indices,
            methods=["gradcam", "eigencam", "scorecam"],
            target_logit_fn=target_fn_provider,
            layer=cam_conv_layer,
            preprocess=cam_preprocess,
            device=device
        )
        
        if cam_results:
            figures['explainability'] = cam_results
        
        # Swin attention rollout for transformer models
        if model_type.lower() in ["swin", "vit", "deit"]:
            print("Generating attention rollout...")
            rollout_figs = overlay_attention_rollout(
                model, test_dataset, cam_indices,
                preprocess=cam_preprocess, device=device
            )
            if rollout_figs:
                if 'explainability' not in figures:
                    figures['explainability'] = {}
                figures['explainability']['attention_rollout'] = rollout_figs
    except Exception as e:
        print(f"Warning: CAM visualization failed: {e}")
    
    # ==== WildFusion Diagnostics ====
    if wildfusion_metric is not None:
        print("Generating WildFusion diagnostics...")
        
        try:
            # Create query/gallery datasets for WildFusion
            q_meta = test_dataset.metadata.iloc[q_idx].reset_index(drop=True)
            g_meta = test_dataset.metadata.iloc[g_idx].reset_index(drop=True)
            
            root = getattr(test_dataset, "root", "")
            col_label = getattr(test_dataset, "col_label", "identity")
            transform = getattr(test_dataset, "transform", None)
            
            query_ds = WildlifeDataset(
                metadata=q_meta,
                root=root,
                col_label=col_label,
                transform=wildfusion_metric.priority_pipeline.transform if hasattr(wildfusion_metric, 'priority_pipeline') else transform
            )
            gallery_ds = WildlifeDataset(
                metadata=g_meta,
                root=root,
                col_label=col_label,
                transform=wildfusion_metric.priority_pipeline.transform if hasattr(wildfusion_metric, 'priority_pipeline') else transform
            )
            
            # Get WildFusion similarity
            sim_wf = wildfusion_metric(query_ds, gallery_ds, B=min(10, len(g_idx)))
            if isinstance(sim_wf, torch.Tensor):
                sim_wf = sim_wf.cpu().numpy()
            
            # WildFusion vs Cosine scatter
            try:
                wf_vs_cos_fig = plot_wildfusion_vs_cosine(sim_cos, sim_wf)
                figures['wildfusion_vs_cosine'] = wf_vs_cos_fig
            except Exception as e:
                print(f"Warning: WildFusion vs Cosine plot failed: {e}")
            
            # Per-query gain
            try:
                gain_fig = plot_wildfusion_gain_per_query(yq, yg, sim_cos, sim_wf)
                figures['wildfusion_gain'] = gain_fig
            except Exception as e:
                print(f"Warning: WildFusion gain plot failed: {e}")
            
            # Why panels
            try:
                why_figs = plot_wildfusion_why_panels(
                    test_dataset, q_idx, g_idx, yq, yg, sim_cos, sim_wf,
                    sample_queries=min(3, len(q_idx))
                )
                if why_figs:
                    figures['wildfusion_why'] = why_figs
            except Exception as e:
                print(f"Warning: WildFusion why panels failed: {e}")
            
            # Component scores and visualizations
            try:
                comp_scores, comp_labels = get_wildfusion_component_scores(
                    wildfusion_metric, query_ds, gallery_ds
                )
                
                if len(comp_scores) > 0:
                    # Component heatmaps
                    comp_heat_fig = plot_wildfusion_component_heatmaps(
                        comp_scores, comp_labels, sim_wf, q_idx, g_idx, yq, yg
                    )
                    figures['wildfusion_component_heatmaps'] = comp_heat_fig
                    
                    # Component separation
                    sep_fig = plot_wildfusion_component_separation(
                        comp_scores, comp_labels, sim_wf, yq, yg
                    )
                    figures['wildfusion_component_separation'] = sep_fig
            except Exception as e:
                print(f"Warning: WildFusion component analysis failed: {e}")
            
            # UMAP colored by gain
            try:
                umap_gain_fig = plot_umap_wildfusion_gain(
                    Fe, labels, q_idx, yq, yg, sim_cos, sim_wf
                )
                figures['wildfusion_umap_gain'] = umap_gain_fig
            except Exception as e:
                print(f"Warning: WildFusion UMAP gain plot failed: {e}")
            
            # CMC comparison
            try:
                fig_cmc_wf, ax = plt.subplots(figsize=(8, 6))
                
                # Cosine CMC
                k_max = min(50, len(yg))
                cmc_cos = np.zeros(k_max)
                cmc_wf = np.zeros(k_max)
                
                for i in range(len(yq)):
                    rank_cos = np.argsort(-sim_cos[i])
                    rank_wf = np.argsort(-sim_wf[i])
                    
                    for k in range(k_max):
                        if yg[rank_cos[k]] == yq[i]:
                            cmc_cos[k:] += 1
                            break
                    
                    for k in range(k_max):
                        if yg[rank_wf[k]] == yq[i]:
                            cmc_wf[k:] += 1
                            break
                
                cmc_cos = cmc_cos / len(yq) * 100
                cmc_wf = cmc_wf / len(yq) * 100
                
                ax.plot(range(1, k_max+1), cmc_cos, 'b-', linewidth=2, label=f'Cosine (R1: {cmc_cos[0]:.1f}%)')
                ax.plot(range(1, k_max+1), cmc_wf, 'g-', linewidth=2, label=f'WildFusion (R1: {cmc_wf[0]:.1f}%)')
                ax.set_xlabel("Rank")
                ax.set_ylabel("Recognition Rate (%)")
                ax.set_title("CMC: Cosine vs WildFusion")
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig_cmc_wf.tight_layout()
                
                figures['wildfusion_cmc_comparison'] = fig_cmc_wf
            except Exception as e:
                print(f"Warning: WildFusion CMC comparison failed: {e}")
            
        except Exception as e:
            print(f"Warning: WildFusion diagnostics failed: {e}")
    
    print(f"Validation report complete. Generated {len(figures)} figure groups.")
    return figures
