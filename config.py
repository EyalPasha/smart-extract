"""
User configuration for smart_extract.py

This file was recreated because the original config was deleted.
You can tweak these values to better match your specific videos.
"""

from pathlib import Path

# --------- CORE PATHS ----------

# Path to the input video file.
# Default: use the full presentation recording (MOV), not the low-res test.
VIDEO_PATH = str(Path("IMG_8313.MOV").resolve())

# Directory where extracted frames will be saved.
OUTPUT_DIR = str(Path("photos").resolve())

# Output image format: "JPG" or "PNG"
# For absolutely highest visual quality, prefer PNG (lossless).
OUTPUT_FORMAT = "PNG"

# PNG compression level (0–9, higher = smaller file, slower to save).
# Compression does NOT reduce quality for PNG, only file size.
# 0 = no compression (largest files, fastest save).
PNG_COMPRESSION = 0

# JPEG quality (only used when OUTPUT_FORMAT = "JPG").
# 100 = best quality, largest files.
JPEG_QUALITY = 100

# Use GPU (RTX 3070) where possible for scoring/processing.
# - If True and a CUDA device is available, some scoring operations
#   (sharpness/brightness) will run on the GPU via PyTorch.
USE_GPU_SCORING = True

# --------- GLOBAL BEST-FRAMES SELECTION ----------

# Main operating mode: scan the whole video at a low FPS and pick the
# absolute best K frames globally (no scene detection involved).
#
# When USE_GLOBAL_BEST_FRAMES = True, the script:
#   - samples frames at GLOBAL_SAMPLE_FPS across the whole video
#   - scores them (sharpness, brightness)
#   - selects up to GLOBAL_TARGET_FRAMES, enforcing a minimum
#     time gap between picks for diversity
#   - saves ONLY those frames into OUTPUT_DIR/best and exits.
USE_GLOBAL_BEST_FRAMES = True

# How many frames you ultimately want.
GLOBAL_TARGET_FRAMES = 100

# Sampling rate in frames per second when scanning the video.
# 2.0 means we inspect ~2 frames per second (~1920 frames for 16 min).
GLOBAL_SAMPLE_FPS = 2.0

# Minimum time (in seconds) between chosen frames to avoid picking many
# almost-identical frames from the same moment.
GLOBAL_MIN_TIME_BETWEEN = 8.0

# Start time (in seconds) for global scanning (skip the beginning).
# For your talk we start at 27 seconds.
GLOBAL_START_TIME_SECONDS = 27.0

# If you ever disable global mode and want to fall back to very simple
# uniform sampling (one frame every N seconds), you can use the values
# below. For now, they are only used in the fallback path.
SIMPLE_SAMPLE_EVERY_N_SECONDS = 5.0
SIMPLE_START_TIME = 27.0  # start uniform sampling from 27s as well


# --------- AUTO-CROP / SCREEN FOCUS ----------

# Cropping controls.
# Set ENABLE_AUTO_CROP = False to completely disable cropping and
# keep the original frame (useful while tuning detection/quality).
ENABLE_AUTO_CROP = False
USE_MANUAL_CROP_ONLY = False

# Manual crop region (currently unused because ENABLE_AUTO_CROP=False).
# Fractions of height/width: 0.0 = top/left, 1.0 = bottom/right.
CROP_TOP = 0.18
CROP_BOTTOM = 0.84
CROP_LEFT = 0.24
CROP_RIGHT = 0.98


# --------- COLOR CORRECTION ----------

# Color correction. For the most natural look (closest to original video),
# keep this OFF so we save raw frames straight from the video.
ENABLE_COLOR_CORRECTION = False

# Stronger color normalization + white balance to reduce purple/yellow
# shifts when filming a projector/screen. Only used if
# ENABLE_COLOR_CORRECTION = True.
AGGRESSIVE_COLOR_CORRECTION = False


# --------- SUPER RESOLUTION (AI UPSCALING) ----------

# Enable RealESRGAN x4 upscaling (if installed).
# Requires:
#   pip install realesrgan basicsr
ENABLE_SUPER_RESOLUTION = True


# --------- MISC / ADVANCED ----------

# You generally shouldn't need to change anything below unless you
# know what you're doing.

# Reserved for future advanced options


