from pathlib import Path
import torch

# --- Paths ---
# 请根据实际情况修改 DATA_DIR
DATA_DIR = Path("") 
TRAIN_IMAGES_DIR = Path("npzs/train_images")
TRAIN_LABELS_DIR = Path("npzs/train_labels")
TEST_IMAGES_DIR = DATA_DIR / "test_images"

# Output Paths
OUTPUT_DIR = Path("./ckpt/swin160_HausdorffDTLoss_mask2")
CHECKPOINT_DIR = Path("vesuvius-surface-detection-3d-checkpoints/pytorch/default/4")

# --- Device ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Model Params ---
# (depth, height, width) - resize volumes to this
MODEL_INPUT_SIZE = (160, 160, 160)  
IN_CHANNELS = 1  # grayscale
OUT_CHANNELS = 3  # background + papyrus (ignore class 2)

# --- Training Params ---
BATCH_SIZE = 1
NUM_WORKERS = 2
MAX_EPOCHS = 100
LEARNING_RATE = 2e-3

# --- Post Processing ---
# Set to True to enable morphological cleaning in inference
ENABLE_POST_PROCESS = False