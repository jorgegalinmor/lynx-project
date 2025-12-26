from __future__ import annotations
from pathlib import Path
from typing import Optional, Sequence, Dict, Any, Tuple
import math
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

def crop_dataset_to_bboxes(
    df: pd.DataFrame,
    out_dir: str | Path,
    *,
    root_dir: str | Path | None = None,
    col_path: str = "path",
    col_id: str = "identity",
    bbox_cols: Sequence[str] = ("bbox_x", "bbox_y", "bbox_w", "bbox_h"),
    preserve_subdirs: bool = True,
    pad_ratio: float = 0.05,
    force_rgb: bool = True,
    drop_bbox_cols: bool = True,
    workers: int = 0,                 # Thread pool; 0 = single-thread
    progress: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Pre-crop a dataset to bounding boxes and return an updated dataframe.

    Parameters
    ----------
    df : DataFrame
        Must contain at least `col_path` and `col_id`. If bbox columns are present
        (default names in `bbox_cols`) and finite, images are cropped to that box.
    out_dir : str | Path
        Directory where cropped images are written.
    root_dir : str | Path | None
        Base directory for resolving relative input paths in `df[col_path]`.
        Also used to compute relative subpaths for mirroring when `preserve_subdirs=True`.
    col_path, col_id, bbox_cols, preserve_subdirs, pad_ratio, force_rgb,
    drop_bbox_cols, workers, progress : see previous docstring.

    Returns
    -------
    (df_out, stats)
    """
    # ---- basic validation
    if col_path not in df.columns:
        raise ValueError(f"Missing '{col_path}' column in dataframe.")
    if col_id not in df.columns:
        raise ValueError(f"Missing '{col_id}' column in dataframe.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root_dir = Path(root_dir).resolve() if root_dir is not None else None

    bbox_present = all(c in df.columns for c in bbox_cols)

    def _is_finite_box(row) -> bool:
        if not bbox_present:
            return False
        try:
            x, y, w, h = (float(row[bbox_cols[0]]), float(row[bbox_cols[1]]),
                          float(row[bbox_cols[2]]), float(row[bbox_cols[3]]))
            return np.isfinite([x, y, w, h]).all() and (w > 1) and (h > 1)
        except Exception:
            return False

    def _expand_clamp(x, y, w, h, pad, W, H) -> tuple[int, int, int, int]:
        dx, dy = w * pad, h * pad
        x0 = max(0, math.floor(x - dx))
        y0 = max(0, math.floor(y - dy))
        x1 = min(W, math.ceil(x + w + dx))
        y1 = min(H, math.ceil(y + h + dy))
        if x1 <= x0 + 1: x1 = min(W, x0 + 2)
        if y1 <= y0 + 1: y1 = min(H, y0 + 2)
        return x0, y0, x1, y1

    def _resolve_src(p: str | Path) -> Path:
        """Return the absolute path to read from, using root_dir for relatives."""
        p = Path(p)
        if p.is_absolute():
            return p
        if root_dir is not None:
            return (root_dir / p).resolve()
        return p.resolve()

    def _relative_to_root_if_possible(p_abs: Path) -> Optional[Path]:
        """If p_abs is under root_dir, return its path relative to root_dir; else None."""
        if root_dir is None:
            return None
        try:
            return p_abs.resolve().relative_to(root_dir)
        except Exception:
            return None

    def _dst_path_for(src_str: str) -> str:
        """
        Decide destination path under out_dir, honoring preserve_subdirs and root_dir.
        - relative src: mirror that relative path if preserve_subdirs else flatten by filename
        - absolute src under root_dir: mirror path relative to root_dir
        - absolute src outside root_dir: flatten by filename
        """
        src = Path(src_str)
        if preserve_subdirs:
            if not src.is_absolute():
                rel = src
            else:
                rel = _relative_to_root_if_possible(src)
                if rel is None:
                    rel = src.name
            dst = out_dir / rel
        else:
            dst = out_dir / src.name
        # keep original extension; default to .jpg if missing
        if dst.suffix == "":
            dst = dst.with_suffix(".jpg")
        return str(dst)

    def _process_one(src_str: str, bb_tuple: Optional[tuple[float,float,float,float]], dst_str: str) -> bool:
        src_abs = _resolve_src(src_str)
        dst = Path(dst_str)
        try:
            with Image.open(src_abs) as im:
                # EXIF orientation correction before cropping
                im = ImageOps.exif_transpose(im)
                if bb_tuple is not None:
                    x, y, w, h = bb_tuple
                    W, H = im.size
                    x0, y0, x1, y1 = _expand_clamp(x, y, w, h, pad_ratio, W, H)
                    im = im.crop((x0, y0, x1, y1))
                if force_rgb and im.mode != "RGB":
                    im = im.convert("RGB")
                dst.parent.mkdir(parents=True, exist_ok=True)
                ext = dst.suffix.lower()
                if ext in {".jpg", ".jpeg"}:
                    im.save(dst, quality=95)
                elif ext in {".png", ".webp", ".tif", ".tiff", ".bmp"}:
                    im.save(dst)
                else:
                    im.save(dst.with_suffix(".jpg"), quality=95)
            return True
        except Exception:
            return False

    # ---- build job list
    src_paths = df[col_path].astype(str).tolist()
    dst_paths = [ _dst_path_for(s) for s in src_paths ]

    if bbox_present:
        bbox_list = []
        for _, row in df.iterrows():
            if _is_finite_box(row):
                bbox_list.append(tuple(float(row[c]) for c in bbox_cols))
            else:
                bbox_list.append(None)
    else:
        bbox_list = [None] * len(df)

    jobs = list(zip(src_paths, bbox_list, dst_paths))

    # ---- run (threads; good for I/O-bound Pillow)
    results: list[bool] = []
    if workers and workers > 0:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            it = ex.map(lambda t: _process_one(*t), jobs)
            results = list(tqdm(it, total=len(jobs), disable=not progress, desc="Cropping"))
    else:
        for t in tqdm(jobs, disable=not progress, desc="Cropping"):
            results.append(_process_one(*t))

    # ---- output df
    out_df = df.copy()
    out_df[col_path] = dst_paths
    out_df["crop_ok"] = results
    if drop_bbox_cols and bbox_present:
        out_df = out_df.drop(columns=list(bbox_cols))

    stats = {
        "total": len(df),
        "with_bbox": int(sum(bb is not None for bb in bbox_list)),
        "saved_ok": int(sum(results)),
        "saved_fail": int(len(results) - sum(results)),
        "out_dir": str(out_dir.resolve()),
        "root_dir": str(root_dir) if root_dir is not None else None,
    }
    return out_df, stats


from data.wildlife_dataset_coco import WildlifeDatasetCOCO
iberian_root = "/scratch/work/galindj1/lynx-project/data/iberianLynxCOCO/data/"
json_path = "/scratch/work/galindj1/lynx-project/data/iberianLynxCOCO/data/annotations/instances_all.json"
images_subdir = "images"             # relative to root

iberian = WildlifeDatasetCOCO(root=iberian_root, json_path=json_path, images_subdir=images_subdir)

print("n_samples:", len(iberian.df), "n_ids:", iberian.df['identity'].nunique())
iberian_df = iberian.df
iberian_df["species"] = "iberian_lynx"
iberian_df["orientation"] = None
iberian_df.loc[iberian.df.category.str.contains("izquierda"), "orientation"] = "left"
iberian_df.loc[iberian.df.category.str.contains("derecha"), "orientation"] = "right"
iberian_df["path"] = iberian_root + iberian_df["path"]
iberian_df["dataset"] = "PropietaryIberian"
iberian_df = iberian_df.rename(columns={"date_captured": "date"})

from crop_dataset import crop_dataset_to_bboxes
iberian_df, stats = crop_dataset_to_bboxes(iberian_df, "data/iberianLynxCOCO-cropped", root_dir=iberian_root)