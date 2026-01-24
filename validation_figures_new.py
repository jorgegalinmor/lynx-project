"""
Validation figures for re-identification model evaluation.
Generates t-SNE/UMAP embeddings, GradCAM visualizations, and retrieval examples.
"""
from __future__ import annotations
from typing import Dict, Optional, List, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
import pandas as pd

from sklearn.manifold import TSNE
try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from wildlife_tools.data.dataset import WildlifeDataset, FeatureDataset
from wildlife_tools.features import DeepFeatures
from wildlife_tools.similarity import CosineSimilarity


# ----------------------------------------------------------------------
# Embedding Visualization (t-SNE / UMAP)
# ----------------------------------------------------------------------
def extract_embeddings(
    model: nn.Module,
    dataset: WildlifeDataset,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract embeddings and labels from dataset using the model."""
    model.eval().to(device)
    
    feature_extractor = DeepFeatures(model, device=device, num_workers=0)
    feats = feature_extractor(dataset)
    
    # Normalize feats to (N, D) numpy array
    if isinstance(feats, torch.Tensor):
        features_arr = feats.detach().cpu().numpy()
    elif isinstance(feats, np.ndarray):
        features_arr = feats
    else:
        feats_list = list(feats)
        if len(feats_list) == 0:
            raise ValueError("DeepFeatures returned an empty feature list")
        first = feats_list[0]
        if isinstance(first, (tuple, list)) and len(first) >= 1:
            feature_vecs = [np.asarray(f[0]).reshape(-1) for f in feats_list]
        else:
            feature_vecs = [np.asarray(f).reshape(-1) for f in feats_list]
        features_arr = np.stack(feature_vecs, axis=0)
    
    labels = np.array(dataset.labels_string)
    return features_arr, labels


def plot_tsne_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 1000,
    perplexity: int = 30,
    seed: int = 42,
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Create t-SNE visualization of embeddings."""
    rng = np.random.default_rng(seed)
    
    # Subsample if too many points
    if len(embeddings) > max_samples:
        idx = rng.choice(len(embeddings), max_samples, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]
    
    # Fit t-SNE
    tsne = TSNE(n_components=2, perplexity=min(perplexity, len(embeddings) - 1), 
                random_state=seed, n_iter=1000)
    coords = tsne.fit_transform(embeddings)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    unique_labels = np.unique(labels)
    n_colors = len(unique_labels)
    cmap = plt.cm.get_cmap('tab20' if n_colors <= 20 else 'viridis', n_colors)
    
    label_to_idx = {lab: i for i, lab in enumerate(unique_labels)}
    colors = [cmap(label_to_idx[lab]) for lab in labels]
    
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=colors, alpha=0.6, s=20)
    ax.set_title(f"t-SNE Embedding Visualization ({len(unique_labels)} identities)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    
    # Add legend for up to 20 classes
    if n_colors <= 20:
        handles = [plt.Line2D([0], [0], marker='o', color='w', 
                              markerfacecolor=cmap(i), markersize=8, label=lab)
                   for i, lab in enumerate(unique_labels)]
        ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), 
                  fontsize=8, ncol=max(1, n_colors // 10))
    
    fig.tight_layout()
    return fig


def plot_umap_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 1000,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 42,
    figsize: Tuple[int, int] = (10, 8),
) -> Optional[plt.Figure]:
    """Create UMAP visualization of embeddings."""
    if not HAS_UMAP:
        return None
    
    rng = np.random.default_rng(seed)
    
    # Subsample if too many points
    if len(embeddings) > max_samples:
        idx = rng.choice(len(embeddings), max_samples, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]
    
    # Fit UMAP
    reducer = UMAP(n_components=2, n_neighbors=min(n_neighbors, len(embeddings) - 1),
                   min_dist=min_dist, random_state=seed)
    coords = reducer.fit_transform(embeddings)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    unique_labels = np.unique(labels)
    n_colors = len(unique_labels)
    cmap = plt.cm.get_cmap('tab20' if n_colors <= 20 else 'viridis', n_colors)
    
    label_to_idx = {lab: i for i, lab in enumerate(unique_labels)}
    colors = [cmap(label_to_idx[lab]) for lab in labels]
    
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=colors, alpha=0.6, s=20)
    ax.set_title(f"UMAP Embedding Visualization ({len(unique_labels)} identities)")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    
    # Add legend for up to 20 classes
    if n_colors <= 20:
        handles = [plt.Line2D([0], [0], marker='o', color='w', 
                              markerfacecolor=cmap(i), markersize=8, label=lab)
                   for i, lab in enumerate(unique_labels)]
        ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), 
                  fontsize=8, ncol=max(1, n_colors // 10))
    
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# GradCAM Visualization
# ----------------------------------------------------------------------
class GradCAM:
    """GradCAM implementation for CNN/ViT models."""
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def __call__(self, x: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        """Generate GradCAM heatmap for input tensor."""
        self.model.eval()
        
        # Forward pass
        output = self.model(x)
        
        # Backward pass on max activation
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[:, output.argmax(dim=1)] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Generate CAM
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3] if self.gradients.dim() == 4 
                                      else [0, 1])
        
        activations = self.activations
        if activations.dim() == 3:  # ViT: (B, N, C) -> reshape to spatial
            B, N, C = activations.shape
            H = W = int(np.sqrt(N - 1))  # exclude CLS token
            activations = activations[:, 1:, :].reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        for i in range(activations.shape[1]):
            activations[:, i, :, :] *= pooled_gradients[i]
        
        heatmap = torch.mean(activations, dim=1).squeeze().cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        
        return output, heatmap


def get_target_layer(model: nn.Module, model_type: str) -> Optional[nn.Module]:
    """Get the target layer for GradCAM based on model architecture."""
    model_type = model_type.lower()
    
    if model_type == "swin" or "swin" in str(type(model)).lower():
        # Swin Transformer: use last norm layer or last stage
        if hasattr(model, 'norm'):
            return model.norm
        if hasattr(model, 'layers'):
            return model.layers[-1]
    elif model_type == "efficient_net" or "efficientnet" in str(type(model)).lower():
        # EfficientNet: use last conv block
        if hasattr(model, 'conv_head'):
            return model.conv_head
        if hasattr(model, 'blocks'):
            return model.blocks[-1]
    elif hasattr(model, 'layer4'):  # ResNet-like
        return model.layer4[-1]
    elif hasattr(model, 'features'):  # Generic CNN
        return model.features[-1]
    
    # Fallback: try to find last BatchNorm or Conv layer
    last_layer = None
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.Conv2d)):
            last_layer = module
    return last_layer


def plot_gradcam(
    model: nn.Module,
    dataset: WildlifeDataset,
    preprocess: Any,
    target_layer: Optional[nn.Module],
    model_type: str,
    device: str = "cuda",
    num_samples: int = 4,
    seed: int = 42,
) -> List[plt.Figure]:
    """Generate GradCAM visualizations for sample images."""
    if target_layer is None:
        target_layer = get_target_layer(model, model_type)
    
    if target_layer is None:
        # Return empty list if we can't find a suitable layer
        return []
    
    model.eval().to(device)
    gradcam = GradCAM(model, target_layer)
    
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    figures = []
    for idx in indices:
        try:
            img, label = dataset[idx]
            if isinstance(img, torch.Tensor):
                img_tensor = img.unsqueeze(0).to(device)
            else:
                img_tensor = preprocess(img).unsqueeze(0).to(device)
            
            img_tensor.requires_grad = True
            
            _, heatmap = gradcam(img_tensor)
            
            # Get original image for display
            if hasattr(dataset, 'metadata') and 'path' in dataset.metadata.columns:
                img_path = dataset.metadata.iloc[idx]['path']
                original_img = Image.open(img_path).convert('RGB')
            else:
                # Denormalize tensor
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                img_display = img.cpu() * std + mean
                img_display = img_display.clamp(0, 1).permute(1, 2, 0).numpy()
                original_img = Image.fromarray((img_display * 255).astype(np.uint8))
            
            # Resize heatmap to match image
            original_img_np = np.array(original_img)
            heatmap_resized = np.array(Image.fromarray(
                (heatmap * 255).astype(np.uint8)
            ).resize((original_img_np.shape[1], original_img_np.shape[0]))) / 255.0
            
            # Create figure
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            
            axes[0].imshow(original_img_np)
            axes[0].set_title(f"Original (ID: {dataset.labels_string[idx]})")
            axes[0].axis('off')
            
            axes[1].imshow(heatmap_resized, cmap='jet')
            axes[1].set_title("GradCAM Heatmap")
            axes[1].axis('off')
            
            # Overlay
            axes[2].imshow(original_img_np)
            axes[2].imshow(heatmap_resized, cmap='jet', alpha=0.5)
            axes[2].set_title("Overlay")
            axes[2].axis('off')
            
            fig.tight_layout()
            figures.append(fig)
            
        except Exception as e:
            print(f"Warning: GradCAM failed for sample {idx}: {e}")
            continue
    
    return figures


# ----------------------------------------------------------------------
# Retrieval Visualization
# ----------------------------------------------------------------------
def plot_retrieval_examples(
    model: nn.Module,
    dataset: WildlifeDataset,
    device: str = "cuda",
    num_queries: int = 6,
    top_k: int = 6,
    seed: int = 42,
    wildfusion_metric: Any = None,
) -> List[plt.Figure]:
    """Generate retrieval visualization showing query and top-k retrieved images."""
    model.eval().to(device)
    
    # Extract embeddings
    embeddings, labels = extract_embeddings(model, dataset, device)
    
    # Group by identity
    groups: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    
    # Select queries (identities with at least 2 images)
    valid_ids = [k for k, v in groups.items() if len(v) >= 2]
    if not valid_ids:
        return []
    
    rng = np.random.default_rng(seed)
    selected_ids = rng.choice(valid_ids, min(num_queries, len(valid_ids)), replace=False)
    
    figures = []
    
    for query_id in selected_ids:
        try:
            # Select query image
            q_idx = int(rng.choice(groups[query_id]))
            
            # Create gallery (exclude query)
            g_idx = [i for i in range(len(labels)) if i != q_idx]
            
            # Compute similarities
            q_emb = embeddings[q_idx:q_idx+1]  # (1, D)
            g_emb = embeddings[g_idx]  # (N-1, D)
            
            # Cosine similarity
            q_norm = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-8)
            g_norm = g_emb / (np.linalg.norm(g_emb, axis=1, keepdims=True) + 1e-8)
            similarities = (q_norm @ g_norm.T).squeeze()
            
            # Get top-k
            top_indices = np.argsort(-similarities)[:top_k]
            top_gallery_indices = [g_idx[i] for i in top_indices]
            top_similarities = similarities[top_indices]
            
            # Create figure
            fig, axes = plt.subplots(1, top_k + 1, figsize=(3 * (top_k + 1), 4))
            
            # Load and display query image
            if hasattr(dataset, 'metadata') and 'path' in dataset.metadata.columns:
                q_path = dataset.metadata.iloc[q_idx]['path']
                q_img = Image.open(q_path).convert('RGB')
            else:
                q_img, _ = dataset[q_idx]
                if isinstance(q_img, torch.Tensor):
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                    q_img = (q_img.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
                    q_img = Image.fromarray((q_img * 255).astype(np.uint8))
            
            axes[0].imshow(q_img)
            axes[0].set_title(f"Query\nID: {query_id}", fontsize=10)
            axes[0].axis('off')
            axes[0].spines[:].set_visible(True)
            axes[0].spines[:].set_color('blue')
            axes[0].spines[:].set_linewidth(3)
            
            # Display retrieved images
            for j, (g_i, sim) in enumerate(zip(top_gallery_indices, top_similarities)):
                if hasattr(dataset, 'metadata') and 'path' in dataset.metadata.columns:
                    g_path = dataset.metadata.iloc[g_i]['path']
                    g_img = Image.open(g_path).convert('RGB')
                else:
                    g_img, _ = dataset[g_i]
                    if isinstance(g_img, torch.Tensor):
                        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                        g_img = (g_img.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
                        g_img = Image.fromarray((g_img * 255).astype(np.uint8))
                
                match = labels[g_i] == query_id
                color = 'green' if match else 'red'
                
                axes[j + 1].imshow(g_img)
                axes[j + 1].set_title(f"#{j+1} (sim: {sim:.3f})\nID: {labels[g_i]}", 
                                      fontsize=9, color=color)
                axes[j + 1].axis('off')
                
                # Add border
                for spine in axes[j + 1].spines.values():
                    spine.set_visible(True)
                    spine.set_color(color)
                    spine.set_linewidth(3)
            
            fig.suptitle(f"Retrieval Results for Query ID: {query_id}", fontsize=12)
            fig.tight_layout()
            figures.append(fig)
            
        except Exception as e:
            print(f"Warning: Retrieval visualization failed for ID {query_id}: {e}")
            continue
    
    return figures


# ----------------------------------------------------------------------
# Main Report Generator
# ----------------------------------------------------------------------
def make_validation_report(
    model: nn.Module,
    test_dataset: WildlifeDataset,
    device: str = "cuda",
    sample_queries: int = 6,
    retrieval_k: int = 6,
    cam_preprocess: Any = None,
    cam_conv_layer: Optional[nn.Module] = None,
    model_type: str = "swin",
    loss_type: str = "arcface",
    wildfusion_metric: Any = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate a comprehensive validation report with multiple visualizations.
    
    Args:
        model: Trained backbone model
        test_dataset: WildlifeDataset for evaluation
        device: Device to run inference on
        sample_queries: Number of query samples for retrieval visualization
        retrieval_k: Number of top retrievals to show
        cam_preprocess: Preprocessing transform for GradCAM
        cam_conv_layer: Target layer for GradCAM (auto-detected if None)
        model_type: Model architecture type ('swin', 'efficient_net', etc.)
        loss_type: Loss function used ('arcface', 'triplet')
        wildfusion_metric: Optional WildFusion metric for enhanced retrieval
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary containing:
        - 'embeddings': dict with 'tsne' and optionally 'umap' figures
        - 'gradcam': list of GradCAM visualization figures
        - 'retrieval': list of retrieval example figures
    """
    figures: Dict[str, Any] = {}
    
    print("Extracting embeddings for visualization...")
    embeddings, labels = extract_embeddings(model, test_dataset, device)
    
    # 1. Embedding visualizations
    print("Generating t-SNE visualization...")
    embedding_figs = {}
    try:
        tsne_fig = plot_tsne_embeddings(embeddings, labels, seed=seed)
        embedding_figs['tsne'] = tsne_fig
    except Exception as e:
        print(f"Warning: t-SNE visualization failed: {e}")
    
    if HAS_UMAP:
        print("Generating UMAP visualization...")
        try:
            umap_fig = plot_umap_embeddings(embeddings, labels, seed=seed)
            if umap_fig is not None:
                embedding_figs['umap'] = umap_fig
        except Exception as e:
            print(f"Warning: UMAP visualization failed: {e}")
    
    if embedding_figs:
        figures['embeddings'] = embedding_figs
    
    # 2. GradCAM visualizations
    print("Generating GradCAM visualizations...")
    try:
        gradcam_figs = plot_gradcam(
            model, test_dataset, cam_preprocess, cam_conv_layer,
            model_type, device, num_samples=4, seed=seed
        )
        if gradcam_figs:
            figures['gradcam'] = gradcam_figs
    except Exception as e:
        print(f"Warning: GradCAM visualization failed: {e}")
    
    # 3. Retrieval visualizations
    print("Generating retrieval examples...")
    try:
        retrieval_figs = plot_retrieval_examples(
            model, test_dataset, device,
            num_queries=sample_queries, top_k=retrieval_k,
            seed=seed, wildfusion_metric=wildfusion_metric
        )
        if retrieval_figs:
            figures['retrieval'] = retrieval_figs
    except Exception as e:
        print(f"Warning: Retrieval visualization failed: {e}")
    
    print(f"Validation report complete. Generated figures: {list(figures.keys())}")
    return figures
