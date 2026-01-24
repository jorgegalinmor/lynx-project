import os
import sys
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from mmpose.apis.inferencers import MMPoseInferencer


# -----------------------------
# AP-10K keypoint mapping
# -----------------------------
AP10K_KEYPOINTS = [
    "left_eye", "right_eye", "nose", "neck", "root_of_tail",
    "left_shoulder", "left_elbow", "left_front_paw",
    "right_shoulder", "right_elbow", "right_front_paw",
    "left_hip", "left_knee", "left_back_paw",
    "right_hip", "right_knee", "right_back_paw",
]
KP_IDX = {name: i for i, name in enumerate(AP10K_KEYPOINTS)}


# -----------------------------
# 1) Auto-bbox from black background
# -----------------------------
def compute_bbox_from_black_bg(
    img_bgr: np.ndarray,
    *,
    black_thr: int = 15,
    min_area_frac: float = 0.001,
) -> tuple[int, int, int, int] | None:
    """
    Compute bbox of non-black pixels.
    Returns (x1,y1,x2,y2) in pixel coords, or None if not found.
    """
    h, w = img_bgr.shape[:2]
    # grayscale: black background ~ 0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    fg = (gray > black_thr).astype(np.uint8) * 255

    # clean up noise
    fg = cv2.medianBlur(fg, 5)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)

    # find contours
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # largest component
    areas = [cv2.contourArea(c) for c in contours]
    i = int(np.argmax(areas))
    area = areas[i]
    if area < (min_area_frac * h * w):
        return None

    x, y, bw, bh = cv2.boundingRect(contours[i])
    x1, y1, x2, y2 = x, y, x + bw, y + bh
    return x1, y1, x2, y2


def pad_and_clip_xyxy(
    box: tuple[int, int, int, int],
    w: int,
    h: int,
    pad_frac: float = 0.15,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px = int(round(bw * pad_frac))
    py = int(round(bh * pad_frac))
    x1 = max(0, x1 - px)
    y1 = max(0, y1 - py)
    x2 = min(w, x2 + px)
    y2 = min(h, y2 + py)
    # ensure valid
    if x2 <= x1: x2 = min(w, x1 + 1)
    if y2 <= y1: y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


# -----------------------------
# 2) Extract keypoints from MMPoseInferencer output
# -----------------------------
def classify_orientation_ap10k(
    kpts: np.ndarray,
    ksc: np.ndarray,
    *,
    min_conf_head: float = 0.35,
    min_conf_body: float = 0.25,
    chain_thresh_px: float = 10.0,
    front_thresh: float = 0.10,
) -> tuple[str, dict]:
    def _kp(name: str, thr: float):
        i = KP_IDX[name]
        c = float(ksc[i])
        if c < thr:
            return None, c
        return np.array(kpts[i], dtype=np.float32), c

    def _x(pt):
        return float(pt[0])

    # Head
    nose, cn = _kp("nose", min_conf_head)
    leye, cle = _kp("left_eye", min_conf_head)
    reye, cre = _kp("right_eye", min_conf_head)
    neck, cneck = _kp("neck", min_conf_head)

    # Body
    tail, ctail = _kp("root_of_tail", min_conf_body)
    lsh, clsh = _kp("left_shoulder", min_conf_body)
    rsh, crsh = _kp("right_shoulder", min_conf_body)
    lhip, clh = _kp("left_hip", min_conf_body)
    rhip, crh = _kp("right_hip", min_conf_body)

    dbg = {
        "conf_nose": cn, "conf_leye": cle, "conf_reye": cre, "conf_neck": cneck,
        "conf_tail": ctail, "conf_lsh": clsh, "conf_rsh": crsh, "conf_lhip": clh, "conf_rhip": crh,
    }

    # front proxy (x)
    head_x = None
    if nose is not None:
        head_x = _x(nose); dbg["head_source"] = "nose"
    elif neck is not None:
        head_x = _x(neck); dbg["head_source"] = "neck"
    elif (leye is not None) and (reye is not None):
        head_x = 0.5 * (_x(leye) + _x(reye)); dbg["head_source"] = "eyes_mid"

    # mid-body proxies
    hips_x = None
    if (lhip is not None) and (rhip is not None):
        hips_x = 0.5 * (_x(lhip) + _x(rhip))
    elif lhip is not None:
        hips_x = _x(lhip)
    elif rhip is not None:
        hips_x = _x(rhip)

    sh_x = None
    if (lsh is not None) and (rsh is not None):
        sh_x = 0.5 * (_x(lsh) + _x(rsh))
    elif lsh is not None:
        sh_x = _x(lsh)
    elif rsh is not None:
        sh_x = _x(rsh)

    tail_x = _x(tail) if tail is not None else None

    dbg["head_x"] = head_x
    dbg["hips_x"] = hips_x
    dbg["shoulders_x"] = sh_x
    dbg["tail_x"] = tail_x

    # -----------------
    # 1) LEFT/RIGHT first
    # -----------------
    right_votes = 0
    left_votes = 0
    checks = []

    def vote_pair(a_name, a_x, b_name, b_x):
        nonlocal right_votes, left_votes
        if a_x is None or b_x is None:
            return
        dx = b_x - a_x
        checks.append((a_name, b_name, dx))
        if abs(dx) < chain_thresh_px:
            return
        if dx > 0:
            right_votes += 1
        else:
            left_votes += 1

    # rear -> front links
    vote_pair("tail", tail_x, "hips", hips_x)
    vote_pair("hips", hips_x, "shoulders", sh_x)
    vote_pair("shoulders", sh_x, "head", head_x)

    dbg["chain_checks"] = checks
    dbg["right_votes"] = right_votes
    dbg["left_votes"] = left_votes

    # strong decision
    if right_votes >= 2 and right_votes > left_votes:
        dbg["reason"] = "body_chain_votes"
        return "right", dbg
    if left_votes >= 2 and left_votes > right_votes:
        dbg["reason"] = "body_chain_votes"
        return "left", dbg

    # weak decision (only if no opposing votes)
    if right_votes == 1 and left_votes == 0:
        dbg["reason"] = "weak_body_chain_right"
        return "right", dbg
    if left_votes == 1 and right_votes == 0:
        dbg["reason"] = "weak_body_chain_left"
        return "left", dbg

    # -----------------
    # 2) BACK only if left/right couldn't be determined
    # -----------------
    head_missing = (nose is None) and (leye is None) and (reye is None) and (neck is None)
    body_present = (tail_x is not None) or (hips_x is not None) or (sh_x is not None)
    if head_missing and body_present:
        dbg["reason"] = "head_missing_body_present_after_lr_fail"
        return "back", dbg

    # -----------------
    # 3) FRONT fallback
    # -----------------
    if (nose is not None) and (leye is not None) and (reye is not None):
        mid_x = 0.5 * (_x(leye) + _x(reye))
        head_w = abs(_x(leye) - _x(reye))
        if head_w > 1e-6:
            dx_norm = (nose[0] - mid_x) / head_w
            dbg["dx_norm_head"] = float(dx_norm)
            if abs(dx_norm) < front_thresh:
                dbg["reason"] = "head_symmetry_front"
                return "front", dbg

    dbg["reason"] = "inconclusive"
    return "unclear", dbg


# --------------------------------
# 2) MMPose inference result parser
# --------------------------------
def extract_first_instance(pred_result: dict):
    """
    MMPoseInferencer yields dicts; predictions format differs slightly across versions.
    This helper tries common layouts and returns (kpts, ksc) for the first instance.
    """
    preds = pred_result.get("predictions", None)
    if preds is None:
        raise KeyError("No 'predictions' in inferencer output")

    # Common cases:
    # - preds is list of images, each contains list of instances
    # - sometimes preds[0] already instance dict
    if isinstance(preds, list) and len(preds) > 0:
        p0 = preds[0]
        if isinstance(p0, list) and len(p0) > 0:
            inst = p0[0]
        elif isinstance(p0, dict):
            inst = p0
        else:
            raise TypeError(f"Unexpected predictions[0] type: {type(p0)}")
    else:
        raise TypeError("Unexpected 'predictions' structure")

    kpts = np.asarray(inst["keypoints"], dtype=np.float32)          # (K,2)
    ksc = np.asarray(inst["keypoint_scores"], dtype=np.float32)     # (K,)
    return kpts, ksc

# -----------------------------
# 4) Main: CSV -> crops + pose + orientation + new CSV
# -----------------------------
def main():
    if len(sys.argv) < 5:
        print(
            "Usage:\n"
            "  uv run python pose_orientation_with_autobbox.py <input.csv> <image_root> <out_csv> <out_crop_dir>\n"
            "\n"
            "Notes:\n"
            "  - CSV must have a 'path' column.\n"
            "  - <image_root> is prepended to 'path' unless it's '.' (for absolute paths).\n"
        )
        sys.exit(1)

    in_csv = sys.argv[1]
    image_root = sys.argv[2]
    out_csv = sys.argv[3]
    out_crop_dir = sys.argv[4]

    os.makedirs(out_crop_dir, exist_ok=True)

    df = pd.read_csv(in_csv)
    if "path" not in df.columns:
        raise ValueError("CSV must contain a 'path' column")

    # Pose model (the one you got working)
    inferencer = MMPoseInferencer(
        pose2d="td-hm_hrnet-w48_8xb64-210e_ap10k-256x256",
        pose2d_weights="models/hrnet_w48_ap10k_256x256-d95ab412_20211029.pth",
        det_model="whole_image",
        device="cuda",
    )

    orientations = []
    reasons = []
    crop_paths = []
    bbox_xyxy_list = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="crop→pose→orientation"):
        rel = str(row["path"])
        img_path = rel if image_root == "." else os.path.join(image_root, rel)

        if not os.path.exists(img_path):
            orientations.append("unclear")
            reasons.append("missing_file")
            crop_paths.append("")
            bbox_xyxy_list.append("")
            continue

        # Load image
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            orientations.append("unclear")
            reasons.append("imread_failed")
            crop_paths.append("")
            bbox_xyxy_list.append("")
            continue

        h, w = img_bgr.shape[:2]

        # Compute bbox from black background
        bbox = compute_bbox_from_black_bg(img_bgr, black_thr=15, min_area_frac=0.001)
        if bbox is None:
            orientations.append("unclear")
            reasons.append("no_fg_bbox")
            crop_paths.append("")
            bbox_xyxy_list.append("")
            continue

        bbox = pad_and_clip_xyxy(bbox, w, h, pad_frac=0.15)
        x1, y1, x2, y2 = bbox
        bbox_xyxy_list.append(f"{x1},{y1},{x2},{y2}")

        crop_bgr = img_bgr[y1:y2, x1:x2].copy()

        # Save crop - maintain original folder structure
        # Get directory structure from original path
        rel_dir = os.path.dirname(rel) if os.path.dirname(rel) else ""
        base = os.path.basename(rel)
        name, ext = os.path.splitext(base)
        
        # Create crop filename with original structure
        crop_name = f"{name}_crop.png"
        if rel_dir:
            crop_subdir = os.path.join(out_crop_dir, rel_dir)
            os.makedirs(crop_subdir, exist_ok=True)
            crop_path = os.path.join(crop_subdir, crop_name)
        else:
            crop_path = os.path.join(out_crop_dir, crop_name)
        
        cv2.imwrite(crop_path, crop_bgr)
        crop_paths.append(crop_path)

        # Run pose on crop
        try:
            pred = next(inferencer(crop_path, return_vis=False))
            kpts, ksc = extract_first_instance(pred)

            # Map keypoints back into original image coordinates by adding crop offset
            kpts_full = kpts.copy()
            kpts_full[:, 0] += x1
            kpts_full[:, 1] += y1

            orient, dbg = classify_orientation_ap10k(kpts_full, ksc)
            orientations.append(orient)
            reasons.append(dbg.get("reason", ""))

        except Exception as e:
            orientations.append("unclear")
            reasons.append(f"err:{type(e).__name__}")

    df["orientation"] = orientations
    df["orientation_reason"] = reasons
    df["autobbox_xyxy"] = bbox_xyxy_list
    df["crop_path"] = crop_paths

    df.to_csv(out_csv, index=False)
    print(f"Saved CSV: {out_csv}")
    print(f"Saved crops in: {out_crop_dir}")


if __name__ == "__main__":
    main()
