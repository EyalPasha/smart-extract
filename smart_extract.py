"""
INTELLIGENT Frame Extraction with GPU Acceleration
- Scans the whole video and finds the globally BEST frames
- Scores frames by sharpness + brightness
- Enforces time spacing so results are diverse, not all from one moment
- Optional GPU-accelerated decoding with Decord
- Optional AI upscaling with RealESRGAN
- Optional auto-cropping & color correction
"""

import cv2
import numpy as np
import sys
import torch
from pathlib import Path
import config as user_config

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    REALESRGAN_AVAILABLE = True
except ImportError:
    REALESRGAN_AVAILABLE = False

try:
    import decord
    from decord import VideoReader, cpu
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False


def calculate_sharpness(frame):
    """Calculate sharpness using Laplacian variance"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def gpu_score_frame(frame_bgr):
    """
    Compute sharpness + brightness on GPU when enabled.

    Returns (sharpness, brightness, combined_score).
    Falls back to CPU if CUDA is not available or USE_GPU_SCORING=False.
    """
    use_gpu = getattr(user_config, "USE_GPU_SCORING", False) and torch.cuda.is_available()

    if not use_gpu:
        # CPU path: reuse existing logic.
        sharp = calculate_sharpness(frame_bgr)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        score = sharp + 0.5 * brightness
        return sharp, brightness, score

    # GPU path: convert to torch tensor on CUDA and compute.
    # Frame is HxWx3 in BGR uint8.
    with torch.no_grad():
        # HWC uint8 -> CHW float32 in [0,1]
        tensor = torch.from_numpy(frame_bgr).to("cuda", non_blocking=True)
        tensor = tensor.permute(2, 0, 1).float() / 255.0

        # Convert to grayscale: simple average of channels.
        gray = tensor.mean(dim=0, keepdim=True)  # 1xHxW

        # Laplacian kernel for sharpness (approximation of cv2.Laplacian).
        lap_kernel = torch.tensor(
            [[0.0,  1.0, 0.0],
             [1.0, -4.0, 1.0],
             [0.0,  1.0, 0.0]],
            device=gray.device,
        ).view(1, 1, 3, 3)

        lap = torch.nn.functional.conv2d(gray, lap_kernel, padding=1)
        sharp = float(lap.pow(2).mean().item())

        # Brightness = mean gray level.
        brightness = float(gray.mean().item() * 255.0)

        score = sharp + 0.5 * brightness

    return sharp, brightness, score


def detect_presentation_screen(frame):
    """Detect the presentation screen and return crop coordinates"""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Find the largest rectangular contour (likely the screen)
        max_area = 0
        best_rect = None

        h, w = frame.shape[:2]
        min_area = (w * h) * 0.15  # Screen should be at least 15% of frame

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                # Get bounding rectangle
                x, y, w_rect, h_rect = cv2.boundingRect(contour)

                if area > max_area and w_rect > 100 and h_rect > 100:
                    max_area = area
                    best_rect = (x, y, w_rect, h_rect)

        return best_rect
    except:
        return None


def normalize_screen_colors(frame):
    """Fix color shifts from screen reflections and lighting"""
    if not user_config.ENABLE_COLOR_CORRECTION:
        return frame

    try:
        # --- Step 1: Local contrast on L channel (CLAHE in LAB) ---
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        if user_config.AGGRESSIVE_COLOR_CORRECTION:
            # --- Step 2: Simple gray-world white balance (per-frame) ---
            # Bring channel means closer together to reduce yellow/purple casts.
            b_ch, g_ch, r_ch = cv2.split(corrected.astype("float32"))
            mean_b, mean_g, mean_r = b_ch.mean(), g_ch.mean(), r_ch.mean()
            mean_gray = (mean_b + mean_g + mean_r) / 3.0

            eps = 1e-6
            b_ch *= (mean_gray / (mean_b + eps))
            g_ch *= (mean_gray / (mean_g + eps))
            r_ch *= (mean_gray / (mean_r + eps))

            wb = cv2.merge([
                np.clip(b_ch, 0, 255),
                np.clip(g_ch, 0, 255),
                np.clip(r_ch, 0, 255),
            ]).astype("uint8")

            corrected = wb

            # --- Step 3: Slight desaturation to reduce color flicker ---
            hsv = cv2.cvtColor(corrected, cv2.COLOR_BGR2HSV).astype("float32")
            h, s, v = cv2.split(hsv)
            s *= 0.85  # keep 85% of saturation
            hsv = cv2.merge([h, np.clip(s, 0, 255), v])
            corrected = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR)

        return corrected
    except:
        return frame


def smart_crop_frame(frame):
    """Auto-crop frame to focus on presentation screen, removing dead space"""
    if not user_config.ENABLE_AUTO_CROP:
        return frame

    h, w = frame.shape[:2]

    # If requested, skip automatic detection and always use manual crop.
    if getattr(user_config, "USE_MANUAL_CROP_ONLY", False) and hasattr(user_config, "CROP_TOP"):
        y1 = int(h * user_config.CROP_TOP)
        y2 = int(h * user_config.CROP_BOTTOM)
        x1 = int(w * user_config.CROP_LEFT)
        x2 = int(w * user_config.CROP_RIGHT)
        return frame[y1:y2, x1:x2]

    # Try to detect the screen automatically
    detected_rect = detect_presentation_screen(frame)

    if detected_rect:
        x, y, w_rect, h_rect = detected_rect
        # Add padding
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w, x + w_rect + padding)
        y2 = min(h, y + h_rect + padding)

        cropped = frame[y1:y2, x1:x2]

        # Only use crop if it's reasonable size
        if cropped.shape[0] > h * 0.3 and cropped.shape[1] > w * 0.3:
            return cropped

    # Fallback: Use manual crop from config if available
    if hasattr(user_config, 'CROP_TOP'):
        y1 = int(h * user_config.CROP_TOP)
        y2 = int(h * user_config.CROP_BOTTOM)
        x1 = int(w * user_config.CROP_LEFT)
        x2 = int(w * user_config.CROP_RIGHT)
        return frame[y1:y2, x1:x2]

    return frame


def print_progress(current, total):
    """Print progress bar"""
    progress = (current / total) if total > 0 else 0
    bar_len = 40
    filled = int(bar_len * progress)
    bar = '[' + '=' * filled + ' ' * (bar_len - filled) + ']'
    sys.stderr.write(f'\r{bar} {progress*100:.1f}% | Processing scene {current}/{total}')
    sys.stderr.flush()


def select_global_best_frames(
    video_path,
    output_dir,
    sr_model,
    sample_fps=2.0,
    target_frames=50,
    min_time_between=8.0,
    start_time_s=0.0,
):
    """
    Global best-frame selector:
    - Sample the entire video at `sample_fps`.
    - Score each sampled frame by sharpness (+ light brightness bonus).
    - Pick up to `target_frames` frames, enforcing a minimum time
      gap `min_time_between` between consecutive picks to ensure
      variety (no 50 almost-identical frames).
    - Apply cropping / color-correction / upscaling and save only
      those frames.
    """
    from pathlib import Path as _Path

    video_path = _Path(video_path)

    # Get fps & total frames using Decord if available, otherwise OpenCV.
    if DECORD_AVAILABLE:
        try:
            decord.bridge.set_bridge('native')
            reader = VideoReader(str(video_path), ctx=cpu(0))
            fps = reader.get_avg_fps() or 30.0
            total_frames = len(reader)
            use_decord = True
        except Exception:
            reader = None
            use_decord = False
    else:
        reader = None
        use_decord = False

    if not use_decord:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    step = max(1, int(fps / max(sample_fps, 0.1)))

    candidates = []  # list of (frame_idx, time_s, score)

    # Pass 1: scan & score candidates (no saving yet).
    print(f"\nScanning video globally at ~{sample_fps:.2f} fps for best frames...")
    import sys as _sys
    bar_len = 40
    start_frame = int(start_time_s * fps)
    frame_indices = list(range(start_frame, total_frames, step))

    for idx, frame_idx in enumerate(frame_indices, start=1):
        # Read frame
        if use_decord:
            try:
                frame = reader[frame_idx].asnumpy()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            except Exception:
                continue
        else:
            if 'cap' not in locals():
                cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

        # Score frame (sharpness + brightness), on GPU when enabled.
        sharp, brightness, score = gpu_score_frame(frame)

        time_s = frame_idx / fps
        candidates.append((frame_idx, time_s, score))

        # Progress bar
        progress = idx / max(len(frame_indices), 1)
        filled = int(bar_len * progress)
        bar = "[" + "=" * filled + " " * (bar_len - filled) + "]"
        _sys.stderr.write(f"\r{bar} {progress*100:5.1f}% | Global scan {idx}/{len(frame_indices)}")
        _sys.stderr.flush()

    if not use_decord and 'cap' in locals():
        cap.release()

    _sys.stderr.write("\n")
    _sys.stderr.flush()

    if not candidates:
        print("No frames could be read during global scan. Falling back to scene-based method.")
        return False

    # Sort by score descending.
    candidates.sort(key=lambda x: x[2], reverse=True)

    # Pass 2: greedy selection with minimum time gap.
    selected = []
    for frame_idx, time_s, score in candidates:
        if all(abs(time_s - s[1]) >= min_time_between for s in selected):
            selected.append((frame_idx, time_s, score))
        if len(selected) >= target_frames:
            break

    if not selected:
        print("Global selection produced no frames. Falling back to scene-based method.")
        return False

    print(f"\nSelected {len(selected)} global best frames (target {target_frames})")

    # Pass 3: re-open video to fetch and save just the selected frames.
    if DECORD_AVAILABLE:
        try:
            decord.bridge.set_bridge('native')
            reader2 = VideoReader(str(video_path), ctx=cpu(0))
            use_decord2 = True
        except Exception:
            reader2 = None
            use_decord2 = False
    else:
        reader2 = None
        use_decord2 = False

    if not use_decord2:
        cap2 = cv2.VideoCapture(str(video_path))

    out_dir = _Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rank, (frame_idx, time_s, score) in enumerate(selected, start=1):
        # Read frame again
        if use_decord2:
            try:
                frame = reader2[frame_idx].asnumpy()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            except Exception:
                continue
        else:
            cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap2.read()
            if not ret:
                continue

        # Apply crop / color / SR like normal path.
        frame = smart_crop_frame(frame)
        frame = normalize_screen_colors(frame)

        if sr_model:
            try:
                frame, _ = sr_model.enhance(frame, outscale=4)
            except Exception:
                pass

        # Recompute score on the final frame for metadata (cheap).
        sharp_final, brightness_final, score_final = gpu_score_frame(frame)

        # Save
        filename = f"best_{rank:03d}_t{time_s:.1f}s_score{int(score_final)}.{user_config.OUTPUT_FORMAT.lower()}"
        filepath = out_dir / filename

        if user_config.OUTPUT_FORMAT.upper() == "PNG":
            cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_PNG_COMPRESSION, user_config.PNG_COMPRESSION])
        else:
            quality = getattr(user_config, "JPEG_QUALITY", 100)
            cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])

    if not use_decord2:
        cap2.release()

    print(f"\nDone! Saved {len(selected)} global best frames to {out_dir}\n")
    return True


def detect_slide_scenes(video_path, sample_every_s, min_scene_len_s, diff_threshold):
    """
    Custom scene (slide) detector for static-camera presentations.

    We periodically sample small grayscale frames, compute mean absolute
    difference between samples, and open a new "scene" whenever the
    difference crosses a threshold and the previous scene has lasted
    at least min_scene_len_s seconds.
    """
    from scenedetect.scene_manager import FrameTimecode

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    step_frames = max(1, int(fps * sample_every_s))

    last_small = None
    last_scene_start = 0
    scenes = []

    # Downscale to speed up diff computation.
    target_w, target_h = 320, 180

    # Progress bar setup
    import sys as _sys
    bar_len = 40

    frame_indices = list(range(0, total_frames, step_frames))

    for idx, frame_idx in enumerate(frame_indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (target_w, target_h))

        if last_small is not None:
            diff = cv2.absdiff(small, last_small)
            score = float(diff.mean())

            # Check if this is a significant slide change.
            elapsed_s = (frame_idx - last_scene_start) / fps
            if score >= diff_threshold and elapsed_s >= min_scene_len_s:
                start_tc = FrameTimecode(last_scene_start, fps=fps)
                end_tc = FrameTimecode(frame_idx, fps=fps)
                scenes.append((start_tc, end_tc))
                last_scene_start = frame_idx

        last_small = small

        # Update progress bar
        progress = idx / max(len(frame_indices), 1)
        filled = int(bar_len * progress)
        bar = "[" + "=" * filled + " " * (bar_len - filled) + "]"
        _sys.stderr.write(f"\r{bar} {progress*100:5.1f}% | Slide samples: {idx}/{len(frame_indices)}  Scenes: {len(scenes)}")
        _sys.stderr.flush()

    # Close last scene if video had any frames.
    if total_frames > 0:
        from scenedetect.scene_manager import FrameTimecode
        start_tc = FrameTimecode(last_scene_start, fps=fps)
        end_tc = FrameTimecode(total_frames - 1, fps=fps)
        scenes.append((start_tc, end_tc))

    # Finish progress line
    _sys.stderr.write("\n")
    _sys.stderr.flush()

    cap.release()
    return scenes


def main():
    video_path = Path(user_config.VIDEO_PATH)
    output_dir = Path(user_config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\nINTELLIGENT SCENE-BASED FRAME EXTRACTION")
    print(f"Device: {device.upper()}")
    print(f"Video: {video_path}")
    print(f"Fast Decode: {DECORD_AVAILABLE}")

    # Initialize AI upscaling if enabled
    sr_model = None
    if user_config.ENABLE_SUPER_RESOLUTION and REALESRGAN_AVAILABLE:
        try:
            print("Loading RealESRGAN 4x upscaling...")
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            sr_model = RealESRGANer(
                scale=4,
                model_path='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
                model=model,
                tile=400,
                tile_pad=10,
                pre_pad=0,
                half=True if device == 'cuda' else False,
                device=device
            )
            print("AI upscaling ready!")
        except Exception as e:
            print(f"Could not load RealESRGAN: {e}")

    # Global best-frames mode: scan whole video & pick top K frames.
    if getattr(user_config, "USE_GLOBAL_BEST_FRAMES", False):
        success = select_global_best_frames(
            video_path,
            output_dir,
            sr_model,
            sample_fps=getattr(user_config, "GLOBAL_SAMPLE_FPS", 2.0),
            target_frames=getattr(user_config, "GLOBAL_TARGET_FRAMES", 50),
            min_time_between=getattr(user_config, "GLOBAL_MIN_TIME_BETWEEN", 8.0),
            start_time_s=getattr(user_config, "GLOBAL_START_TIME_SECONDS", 0.0),
        )
        if success:
            return

    # Very simple uniform sampling fallback (no scene detection).
    print("\nGlobal selection failed or disabled. Falling back to simple uniform sampling.\n")

    # Get FPS & total frames
    if DECORD_AVAILABLE:
        try:
            decord.bridge.set_bridge('native')
            reader = VideoReader(str(video_path), ctx=cpu(0))
            fps = reader.get_avg_fps() or 30.0
            total_frames = len(reader)
            use_decord = True
        except Exception:
            reader = None
            use_decord = False
    else:
        reader = None
        use_decord = False

    if not use_decord:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Compute step in frames from SIMPLE_SAMPLE_EVERY_N_SECONDS
    step = max(1, int(fps * getattr(user_config, "SIMPLE_SAMPLE_EVERY_N_SECONDS", 5.0)))
    start_frame = int(fps * getattr(user_config, "SIMPLE_START_TIME", 0.0))

    print(f"Sampling one frame every {getattr(user_config, 'SIMPLE_SAMPLE_EVERY_N_SECONDS', 5.0)}s (~every {step} frames)")

    frame_indices = list(range(start_frame, total_frames, step))
    bar_len = 40

    for idx, frame_idx in enumerate(frame_indices, start=1):
        # Read frame
        if use_decord:
            try:
                frame = reader[frame_idx].asnumpy()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            except Exception:
                continue
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

        # Apply crop / color / SR
        frame = smart_crop_frame(frame)
        frame = normalize_screen_colors(frame)

        if sr_model:
            try:
                frame, _ = sr_model.enhance(frame, outscale=4)
            except Exception:
                pass

        time_s = frame_idx / fps
        sharpness, brightness, score = gpu_score_frame(frame)
        filename = f"uniform_t{time_s:.1f}s_score{int(score)}.{user_config.OUTPUT_FORMAT.lower()}"
        filepath = output_dir / filename

        if user_config.OUTPUT_FORMAT.upper() == "PNG":
            cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_PNG_COMPRESSION, user_config.PNG_COMPRESSION])
        else:
            quality = getattr(user_config, "JPEG_QUALITY", 100)
            cv2.imwrite(str(filepath), frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])

        # Progress bar
        progress = idx / max(len(frame_indices), 1)
        filled = int(bar_len * progress)
        bar = "[" + "=" * filled + " " * (bar_len - filled) + "]"
        sys.stderr.write(f"\r{bar} {progress*100:5.1f}% | Uniform frames {idx}/{len(frame_indices)}")
        sys.stderr.flush()

    if not use_decord:
        cap.release()

    sys.stderr.write("\n")
    sys.stderr.flush()

    print(f"\nDone! Saved {len(frame_indices)} uniformly sampled frames to {output_dir}\n")


if __name__ == "__main__":
    main()
