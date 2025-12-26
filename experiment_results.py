# io_train_result.py
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, Any, Tuple
import json, pickle, time, os, shutil, tempfile
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

# Your dataclass
# @dataclass
# class TrainResult:
#     model: torch.nn.Module
#     metrics: Dict[str, float]
#     figures: Dict[str, plt.Figure | list[plt.Figure]]
#     hparams: Dict[str, object]

def _json_default(o):
    # make JSON robust for numpy scalars/arrays, pathlib, etc.
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, (np.ndarray,)): return o.tolist()
    if isinstance(o, Path): return str(o)
    raise TypeError(f"Object of type {type(o)} is not JSON serializable")


def _get_dir_size(path: Path) -> int:
    """Get total size of a directory in bytes."""
    total = 0
    try:
        for entry in path.rglob('*'):
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except (OSError, PermissionError):
                    pass
    except (OSError, PermissionError):
        pass
    return total


def _free_up_disk_space(min_required_bytes: int) -> int:
    """
    Try to free up disk space by clearing common cache directories.
    Returns the amount of space freed in bytes.
    """
    home = Path.home()
    
    # Directories to clean, in order of priority (least important first)
    cache_dirs = [
        home / ".cache" / "pip",           # pip cache
        home / ".cache" / "huggingface",   # HF model cache (can be re-downloaded)
        home / ".cache" / "torch",         # torch hub cache
        home / ".vscode-server" / "data" / "CachedExtensionVSIXs",  # VS Code extension cache
        home / ".vscode-server" / "data" / "logs",  # VS Code logs
        home / ".cache",                   # General cache (careful - clears everything)
    ]
    
    freed_bytes = 0
    
    for cache_dir in cache_dirs:
        if not cache_dir.exists():
            continue
            
        dir_size = _get_dir_size(cache_dir)
        if dir_size == 0:
            continue
            
        print(f"[INFO] Clearing cache directory: {cache_dir} ({dir_size / 1024**2:.1f}MB)")
        
        try:
            # For the general .cache directory, only clear subdirectories, not the whole thing
            if cache_dir == home / ".cache":
                # Clear specific subdirectories that are safe to remove
                safe_subdirs = ['pip', 'huggingface', 'torch', 'matplotlib', 'fontconfig']
                for subdir_name in safe_subdirs:
                    subdir = cache_dir / subdir_name
                    if subdir.exists():
                        subdir_size = _get_dir_size(subdir)
                        shutil.rmtree(subdir, ignore_errors=True)
                        freed_bytes += subdir_size
                        print(f"[INFO] Cleared {subdir} ({subdir_size / 1024**2:.1f}MB)")
            else:
                shutil.rmtree(cache_dir, ignore_errors=True)
                freed_bytes += dir_size
                print(f"[INFO] Cleared {cache_dir} ({dir_size / 1024**2:.1f}MB)")
                
        except Exception as e:
            print(f"[WARNING] Failed to clear {cache_dir}: {e}")
            
        # Check if we've freed enough space
        if freed_bytes >= min_required_bytes:
            break
    
    print(f"[INFO] Total space freed: {freed_bytes / 1024**2:.1f}MB")
    return freed_bytes


def _check_disk_space(
    path: Path,
    required_bytes: int = 500 * 1024 * 1024,
    auto_cleanup: bool = True
) -> None:
    """
    Check if there's enough disk space (default: 500MB minimum).
    If auto_cleanup is True, will attempt to free space by clearing cache directories.
    """
    try:
        stat = os.statvfs(path)
        free_bytes = stat.f_bavail * stat.f_frsize
        
        if free_bytes < required_bytes:
            print(f"[WARNING] Low disk space: {free_bytes / 1024**2:.1f}MB available, "
                  f"need at least {required_bytes / 1024**2:.1f}MB")
            
            if auto_cleanup:
                print("[INFO] Attempting to free up disk space...")
                freed = _free_up_disk_space(required_bytes - free_bytes)
                
                # Re-check after cleanup
                stat = os.statvfs(path)
                free_bytes = stat.f_bavail * stat.f_frsize
                print(f"[INFO] After cleanup: {free_bytes / 1024**2:.1f}MB available")
                
            if free_bytes < required_bytes:
                raise IOError(
                    f"Insufficient disk space: {free_bytes / 1024**2:.1f}MB available, "
                    f"need at least {required_bytes / 1024**2:.1f}MB. "
                    f"Consider manually clearing more space or using a different output directory."
                )
    except OSError as e:
        # If we can't check, log warning but continue
        print(f"[WARNING] Could not check disk space: {e}")


def _atomic_torch_save(
    obj: Any,
    path: Path,
    max_retries: int = 3,
    retry_delay: float = 2.0
) -> None:
    """
    Save a PyTorch object atomically with retry logic.
    
    Writes to a temporary file first, then renames to avoid corruption
    from interrupted writes (common on NFS/cluster filesystems).
    """
    path = Path(path)
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    
    last_error = None
    for attempt in range(max_retries):
        # Create temp file in same directory (ensures same filesystem for atomic rename)
        fd, tmp_path = tempfile.mkstemp(
            suffix='.tmp',
            prefix=path.stem + '_',
            dir=parent
        )
        tmp_path = Path(tmp_path)
        
        try:
            os.close(fd)  # Close the file descriptor, torch.save will open it
            
            # Save to temp file
            torch.save(obj, tmp_path)
            
            # Ensure data is flushed to disk before rename
            # This is critical on NFS
            with open(tmp_path, 'rb') as f:
                os.fsync(f.fileno())
            
            # Atomic rename (on POSIX systems)
            tmp_path.rename(path)
            return  # Success!
            
        except Exception as e:
            last_error = e
            # Clean up temp file on failure
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            
            if attempt < max_retries - 1:
                print(f"[WARNING] torch.save failed (attempt {attempt + 1}/{max_retries}): {e}")
                print(f"[WARNING] Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
            else:
                raise RuntimeError(
                    f"Failed to save {path} after {max_retries} attempts. "
                    f"Last error: {last_error}"
                ) from last_error


def _safe_json_save(obj: Any, path: Path, **json_kwargs) -> None:
    """Save JSON atomically."""
    path = Path(path)
    tmp_path = path.with_suffix('.tmp')
    try:
        with open(tmp_path, 'w') as f:
            json.dump(obj, f, **json_kwargs)
            f.flush()
            os.fsync(f.fileno())
        tmp_path.rename(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

def save_train_result(
    out_dir: str | Path,
    res: "TrainResult",
    *,
    model_state_name: str = "model_state.pt",
    save_fig_pickles: bool = False,
    fig_dpi: int = 200,
    check_disk_space: bool = True,
    min_disk_space_mb: int = 500,
    max_save_retries: int = 3
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)

    # Check disk space before attempting to save large files
    if check_disk_space:
        _check_disk_space(out, required_bytes=min_disk_space_mb * 1024 * 1024)

    # Use atomic save with retries for the model (the largest and most critical file)
    print(f"[INFO] Saving model state dict to {out / model_state_name}")
    _atomic_torch_save(
        res.model.state_dict(),
        out / model_state_name,
        max_retries=max_save_retries
    )
    print(f"[INFO] Model state dict saved successfully")

    _safe_json_save(res.metrics, out / "metrics.json", indent=2, default=_json_default)
    _safe_json_save(res.hparams, out / "hparams.json", indent=2, default=_json_default)

    fig_manifest: Dict[str, Any] = {}

    for key, fig_or_list in res.figures.items():
        # Case 1: list/tuple of figures
        if isinstance(fig_or_list, (list, tuple)):
            paths = []
            for i, fig in enumerate(fig_or_list):
                if not hasattr(fig, "savefig"):
                    continue
                png = out / "figures" / f"{key}_{i}.png"
                fig.savefig(png, dpi=fig_dpi, bbox_inches="tight")
                paths.append(png.name)

                if save_fig_pickles:
                    pkl = out / "figures" / f"{key}_{i}.pickle"
                    with open(pkl, "wb") as f:
                        pickle.dump(fig, f)
                
                plt.close(fig)

            fig_manifest[key] = {"files": paths, "pickled": bool(save_fig_pickles)}

        # ✅ Case 2: dict of figures, e.g. {'umap': fig, 'tsne': fig, ...}
        # or dict of lists, e.g. {'gradcam': [fig1, fig2], ...}
        elif isinstance(fig_or_list, dict):
            entry: Dict[str, Any] = {}
            for subkey, subfig_or_list in fig_or_list.items():
                # Handle subkey that contains a list of figures
                if isinstance(subfig_or_list, (list, tuple)):
                    paths = []
                    for i, fig in enumerate(subfig_or_list):
                        if not hasattr(fig, "savefig"):
                            continue
                        png = out / "figures" / f"{key}_{subkey}_{i}.png"
                        fig.savefig(png, dpi=fig_dpi, bbox_inches="tight")
                        paths.append(png.name)
                        
                        if save_fig_pickles:
                            pkl = out / "figures" / f"{key}_{subkey}_{i}.pickle"
                            with open(pkl, "wb") as f:
                                pickle.dump(fig, f)
                        
                        plt.close(fig)
                    
                    if paths:
                        entry[subkey] = {"files": paths, "pickled": bool(save_fig_pickles)}
                # Handle subkey that contains a single figure
                else:
                    fig = subfig_or_list
                    if not hasattr(fig, "savefig"):
                        continue
                    png = out / "figures" / f"{key}_{subkey}.png"
                    fig.savefig(png, dpi=fig_dpi, bbox_inches="tight")

                    sub_entry = {"file": png.name}
                    if save_fig_pickles:
                        pkl = out / "figures" / f"{key}_{subkey}.pickle"
                        with open(pkl, "wb") as f:
                            pickle.dump(fig, f)
                        sub_entry["pickled"] = True
                    
                    plt.close(fig)

                    entry[subkey] = sub_entry

            if entry:  # Only add if we saved at least one figure
                fig_manifest[key] = entry

        # Case 3: single figure
        else:
            fig = fig_or_list
            if not hasattr(fig, "savefig"):
                continue
            png = out / "figures" / f"{key}.png"
            fig.savefig(png, dpi=fig_dpi, bbox_inches="tight")
            entry = {"file": png.name}
            if save_fig_pickles:
                pkl = out / "figures" / f"{key}.pickle"
                with open(pkl, "wb") as f:
                    pickle.dump(fig, f)
                entry["pickled"] = True
            
            plt.close(fig)
            fig_manifest[key] = entry

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": {"format": "state_dict", "file": model_state_name},
        "files": {"metrics": "metrics.json", "hparams": "hparams.json", "figures": fig_manifest},
        "versions": {"torch": torch.__version__, "matplotlib": matplotlib.__version__},
    }
    _safe_json_save(manifest, out / "manifest.json", indent=2)

    print(f"[INFO] TrainResult saved successfully to {out}")
    return out


def load_train_result(
    in_dir: str | Path,
    model_builder: Callable[[], torch.nn.Module],
    *,
    map_location: str = "cpu",
    weights_file: str | None = None,
    try_load_figure_pickles: bool = True
) -> "TrainResult":
    """
    Recreates TrainResult. You must provide a `model_builder()` that returns the
    same architecture used for training. Weights are loaded via state_dict.
    Figures are returned if pickles exist; otherwise this will keep the figure
    entries as file path strings (to avoid brittle pickle loads).
    """
    in_dir = Path(in_dir)
    with open(in_dir / "manifest.json", "r") as f:
        manifest = json.load(f)

    # 1) Rebuild model & load weights (state_dict is the PyTorch best practice)
    model = model_builder()
    weights_name = weights_file or manifest["model"]["file"]
    # Using weights_only/map_location is recommended in recent docs. :contentReference[oaicite:5]{index=5}
    state = torch.load(in_dir / weights_name, map_location=map_location, weights_only=True)
    model.load_state_dict(state)

    # 2) Load metrics & hparams
    with open(in_dir / manifest["files"]["metrics"], "r") as f:
        metrics = json.load(f)
    with open(in_dir / manifest["files"]["hparams"], "r") as f:
        hparams = json.load(f)

    # 3) Recreate figures dict
    figures: Dict[str, Any] = {}
    fig_root = in_dir / "figures"
    for key, entry in manifest["files"]["figures"].items():
        # Handle nested dict structure (e.g., explainability plots)
        if isinstance(entry, dict) and any(isinstance(v, dict) for v in entry.values()):
            # This is a nested dict like {'gradcam': {'files': [...], 'pickled': True}, ...}
            sub_figures = {}
            for subkey, sub_entry in entry.items():
                if try_load_figure_pickles and isinstance(sub_entry, dict):
                    # Handle list of figures
                    if "files" in sub_entry and sub_entry.get("pickled"):
                        figs = []
                        for name in sub_entry["files"]:
                            pkl = fig_root / (Path(name).with_suffix(".pickle").name)
                            if pkl.exists():
                                with open(pkl, "rb") as f:
                                    figs.append(pickle.load(f))
                        if figs:
                            sub_figures[subkey] = figs
                            continue
                    # Handle single figure
                    elif "file" in sub_entry and sub_entry.get("pickled"):
                        pkl = fig_root / (Path(sub_entry["file"]).with_suffix(".pickle").name)
                        if pkl.exists():
                            with open(pkl, "rb") as f:
                                sub_figures[subkey] = pickle.load(f)
                            continue
                # Fallback to entry
                sub_figures[subkey] = sub_entry
            figures[key] = sub_figures
        # Handle top-level list or single figure
        elif try_load_figure_pickles and isinstance(entry, dict):
            # single figure
            if "file" in entry and entry.get("pickled"):
                pkl = fig_root / (Path(entry["file"]).with_suffix(".pickle").name)
                if pkl.exists():
                    with open(pkl, "rb") as f:
                        figures[key] = pickle.load(f)
                    continue
            # list of figures
            if "files" in entry and entry.get("pickled"):
                figs = []
                for name in entry["files"]:
                    pkl = fig_root / (Path(name).with_suffix(".pickle").name)
                    if pkl.exists():
                        with open(pkl, "rb") as f:
                            figs.append(pickle.load(f))
                if figs:
                    figures[key] = figs
                    continue
        # fallback: return image file paths (PNG/SVG) instead of actual Figure objects
        figures[key] = entry

    # 4) Package back into TrainResult
    return TrainResult(model=model, metrics=metrics, figures=figures, hparams=hparams)
