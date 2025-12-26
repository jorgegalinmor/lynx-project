import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import cv2

from huggingface_hub import login


def setup_hf_auth(token_file: str = "sam3-token"):
    """
    Set up Hugging Face authentication for SAM3 checkpoint downloads.
    
    Reads the token from a file to enable non-interactive authentication
    (useful for SLURM jobs).
    
    Parameters
    ----------
    token_file : str
        Path to file containing the Hugging Face token
    """
    token_path = Path(__file__).parent / token_file
    if token_path.exists():
        token = token_path.read_text().strip()
        login(token=token)
        print(f"Logged in to Hugging Face using token from {token_file}")
    else:
        print(f"Warning: {token_file} not found. Assuming already authenticated via `hf auth login`")


# Set up authentication before importing sam3
setup_hf_auth()

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def load_sam3_processor() -> tuple:
    """
    Load SAM3 model and processor.
    
    Returns
    -------
    model : SAM3 model
    processor : Sam3Processor
    """
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    return model, processor


def xywh_to_xyxy(bbox_xywh: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = bbox_xywh
    return int(x), int(y), int(x + w), int(y + h)


def _clip_box_xyxy(box, w, h):
    x1, y1, x2, y2 = box
    x1 = int(max(0, min(x1, w - 1)))
    y1 = int(max(0, min(y1, h - 1)))
    x2 = int(max(1, min(x2, w)))
    y2 = int(max(1, min(y2, h)))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def _run_sam3_text_prompt(processor: Sam3Processor, pil_image: Image.Image, text_prompt: str):
    """Run SAM3 with a text prompt and return masks and scores."""
    with torch.inference_mode():
        inference_state = processor.set_image(pil_image)
        output = processor.set_text_prompt(state=inference_state, prompt=text_prompt)
    return output.get("masks"), output.get("scores")


def _run_sam3_point_prompt(processor: Sam3Processor, pil_image: Image.Image, points: list, labels: list):
    """Run SAM3 with point prompts and return masks and scores."""
    with torch.inference_mode():
        inference_state = processor.set_image(pil_image)
        output = processor.set_point_prompt(
            state=inference_state,
            point_coords=points,
            point_labels=labels
        )
    return output.get("masks"), output.get("scores")


def _run_sam3_box_prompt(processor: Sam3Processor, pil_image: Image.Image, box: list):
    """Run SAM3 with a box prompt and return masks and scores."""
    with torch.inference_mode():
        inference_state = processor.set_image(pil_image)
        output = processor.set_box_prompt(state=inference_state, box=box)
    return output.get("masks"), output.get("scores")


def _extract_best_mask(masks, scores) -> np.ndarray | None:
    """Extract the best mask from SAM3 output."""
    if masks is None or (hasattr(masks, '__len__') and len(masks) == 0):
        return None
    
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()
    
    # Handle different mask shapes
    if masks.ndim == 4:
        # Shape: (batch, num_masks, H, W) - take first batch
        masks = masks[0]
        scores = scores[0] if scores.ndim > 1 else scores
    
    if masks.ndim == 3:
        # Shape: (num_masks, H, W)
        best_idx = int(np.argmax(scores))
        best_idx = min(best_idx, masks.shape[0] - 1)
        return masks[best_idx].astype(bool)
    else:
        # Shape: (H, W)
        return masks.astype(bool)


def segment_lynx_with_sam3(
    processor: Sam3Processor,
    image_rgb: np.ndarray,
    bbox_xywh: tuple[int, int, int, int] | None = None,
    *,
    text_prompt: str = "a lynx",
    pad_frac: float = 0.10,
    use_fallbacks: bool = True,
):
    """
    Segment a lynx using SAM3 with a text prompt, with fallback strategies.

    Parameters
    ----------
    processor : Sam3Processor
        SAM3 image processor
    image_rgb : np.ndarray
        HxWx3 uint8 RGB image
    bbox_xywh : (x, y, w, h) or None
        Optional bounding box in pixel coords. If provided, crops around it.
    text_prompt : str
        Text description of the object to segment (e.g., "a lynx")
    pad_frac : float
        Adds padding around bbox before segmentation (only used if bbox provided).
    use_fallbacks : bool
        If True, try alternative prompts when text prompt fails.

    Returns
    -------
    mask_full : np.ndarray (H, W) bool
        Mask in original image coordinates (True = lynx, False = background).
    segmented_rgb : np.ndarray (H, W, 3) uint8
        Background set to black, lynx preserved.
    """
    assert image_rgb.ndim == 3 and image_rgb.shape[2] == 3
    H, W, _ = image_rgb.shape

    # Convert numpy array to PIL Image
    pil_image = Image.fromarray(image_rgb)

    # If bounding box is provided, crop the image first
    if bbox_xywh is not None:
        bbox_xyxy = xywh_to_xyxy(bbox_xywh)
        bbox_xyxy = _clip_box_xyxy(bbox_xyxy, W, H)
        
        # Add padding around the bounding box
        x1, y1, x2, y2 = bbox_xyxy
        bw = x2 - x1
        bh = y2 - y1
        pad_x = int(round(bw * pad_frac))
        pad_y = int(round(bh * pad_frac))
        x1c = max(0, x1 - pad_x)
        y1c = max(0, y1 - pad_y)
        x2c = min(W, x2 + pad_x)
        y2c = min(H, y2 + pad_y)
        
        # Crop the image
        crop_rgb = image_rgb[y1c:y2c, x1c:x2c].copy()
        pil_image = Image.fromarray(crop_rgb)
        crop_offset = (x1c, y1c)
        crop_shape = crop_rgb.shape[:2]
    else:
        crop_offset = (0, 0)
        crop_shape = (H, W)

    crop_h, crop_w = crop_shape
    mask_crop = None
    method_used = None

    # Strategy 1: Try primary text prompt
    masks, scores = _run_sam3_text_prompt(processor, pil_image, text_prompt)
    mask_crop = _extract_best_mask(masks, scores)
    if mask_crop is not None and mask_crop.sum() > 0:
        method_used = f"text:'{text_prompt}'"
    
    # Strategy 2: Try alternative text prompts
    if use_fallbacks and (mask_crop is None or mask_crop.sum() == 0):
        alt_prompts = ["a cat", "animal", "a wild cat", "feline", "mammal"]
        for alt_prompt in alt_prompts:
            masks, scores = _run_sam3_text_prompt(processor, pil_image, alt_prompt)
            mask_crop = _extract_best_mask(masks, scores)
            if mask_crop is not None and mask_crop.sum() > 0:
                method_used = f"text:'{alt_prompt}'"
                print(f"  Fallback succeeded with text prompt: '{alt_prompt}'")
                break
    
    # Strategy 3: Try center point prompt
    if use_fallbacks and (mask_crop is None or mask_crop.sum() == 0):
        center_x, center_y = crop_w // 2, crop_h // 2
        points = [[center_x, center_y]]
        labels = [1]  # 1 = foreground point
        try:
            masks, scores = _run_sam3_point_prompt(processor, pil_image, points, labels)
            mask_crop = _extract_best_mask(masks, scores)
            if mask_crop is not None and mask_crop.sum() > 0:
                method_used = "point:center"
                print(f"  Fallback succeeded with center point prompt")
        except Exception as e:
            print(f"  Point prompt failed: {e}")
    
    # Strategy 4: Try multiple point grid
    if use_fallbacks and (mask_crop is None or mask_crop.sum() == 0):
        # 3x3 grid of points in the center region
        points = []
        labels = []
        for fy in [0.3, 0.5, 0.7]:
            for fx in [0.3, 0.5, 0.7]:
                points.append([int(crop_w * fx), int(crop_h * fy)])
                labels.append(1)
        try:
            masks, scores = _run_sam3_point_prompt(processor, pil_image, points, labels)
            mask_crop = _extract_best_mask(masks, scores)
            if mask_crop is not None and mask_crop.sum() > 0:
                method_used = "point:grid"
                print(f"  Fallback succeeded with 3x3 point grid")
        except Exception as e:
            print(f"  Point grid failed: {e}")

    # Strategy 5: Try box prompt (whole crop)
    if use_fallbacks and (mask_crop is None or mask_crop.sum() == 0):
        # Use the whole crop as a box prompt with small margin
        margin = 5
        box = [margin, margin, crop_w - margin, crop_h - margin]
        try:
            masks, scores = _run_sam3_box_prompt(processor, pil_image, box)
            mask_crop = _extract_best_mask(masks, scores)
            if mask_crop is not None and mask_crop.sum() > 0:
                method_used = "box:full"
                print(f"  Fallback succeeded with box prompt")
        except Exception as e:
            print(f"  Box prompt failed: {e}")
    
    # Handle the case where no masks are found after all strategies
    if mask_crop is None or mask_crop.sum() == 0:
        print(f"Warning: No masks found after trying all strategies")
        mask_full = np.zeros((H, W), dtype=bool)
        segmented = image_rgb.copy()
        return mask_full, segmented
    
    # If we cropped, paste mask back into full image coordinates
    if bbox_xywh is not None:
        mask_full = np.zeros((H, W), dtype=bool)
        x1c, y1c = crop_offset
        ch, cw = crop_shape
        # Ensure mask_crop matches crop dimensions
        if mask_crop.shape != (ch, cw):
            mask_crop = cv2.resize(
                mask_crop.astype(np.uint8),
                (cw, ch),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        mask_full[y1c:y1c+ch, x1c:x1c+cw] = mask_crop
    else:
        # Resize mask to original image size if needed
        if mask_crop.shape != (H, W):
            mask_crop = cv2.resize(
                mask_crop.astype(np.uint8),
                (W, H),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        mask_full = mask_crop

    # Apply black background - keep lynx (mask=True), zero out background
    segmented = image_rgb.copy()
    segmented[~mask_full] = 0

    return mask_full, segmented


if __name__ == "__main__":
    import glob
    
    # Directory containing images
    image_dir = Path(__file__).parent / "data/iberianLynxCOCO-cropped/images"
    
    # Output directory for segmented images
    output_dir = Path(__file__).parent / "data/iberianLynxCOCO-cropped/images-segmented"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all image files (JPG, jpg, PNG, png)
    image_patterns = ["*.JPG", "*.jpg", "*.jpeg", "*.JPEG", "*.png", "*.PNG"]
    image_files = []
    for pattern in image_patterns:
        image_files.extend(image_dir.glob(pattern))
    
    image_files = sorted(set(image_files))  # Remove duplicates and sort
    
    print(f"Found {len(image_files)} images to process")
    print(f"Output directory: {output_dir}")
    
    # Load SAM3 model once
    print("Loading SAM3 model...")
    model, processor = load_sam3_processor()
    print("Model loaded.")
    
    # Process each image
    processed_count = 0
    skipped_existing = 0
    skipped_no_mask = 0
    
    for i, image_path in enumerate(image_files, 1):
        # Check if output file already exists
        output_path = output_dir / image_path.name
        if output_path.exists():
            #print(f"[{i}/{len(image_files)}] Skipping (already exists): {image_path.name}")
            skipped_existing += 1
            continue
        
        print(f"\n[{i}/{len(image_files)}] Processing: {image_path.name}")
        
        # Load the image
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"  Warning: Could not read {image_path}, skipping...")
            continue
            
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Full image bounding box
        H, W = image_rgb.shape[:2]
        x, y, w, h = 0, 0, W, H
        
        # Segment using text prompt "a lynx"
        mask, seg = segment_lynx_with_sam3(
            processor,
            image_rgb,
            bbox_xywh=(x, y, w, h),
            text_prompt="a lynx",
            pad_frac=0.15,
        )
        
        # Skip writing if no masks were found
        if mask.sum() == 0:
            print(f"  No mask found, skipping write.")
            skipped_no_mask += 1
            continue
        
        # Save the segmented image to output directory
        cv2.imwrite(str(output_path), cv2.cvtColor(seg, cv2.COLOR_RGB2BGR))
        print(f"  Mask coverage: {mask.sum() / mask.size * 100:.1f}% of image")
        processed_count += 1

    print(f"\nDone! Processed {processed_count} images.")
    print(f"Skipped {skipped_existing} existing, {skipped_no_mask} with no mask.")
    print(f"Segmented images saved to: {output_dir}")
