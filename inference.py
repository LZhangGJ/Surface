import os
import zipfile
import tifffile
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from monai.networks.nets import SwinUNETR

import config as cfg
from dataset import SurfaceDataModule, SurfaceDataset3D
from model import SurfaceSegmentation3D
from utils import get_best_checkpoint, post_process_3d

def main():
    # 1. Prepare Model Architecture
    net = SwinUNETR(
        in_channels=cfg.IN_CHANNELS,
        out_channels=cfg.OUT_CHANNELS,
        feature_size=48,
        use_v2=True,
        drop_rate=0.2,
        attn_drop_rate=0.2,
        dropout_path_rate=0.2,
    )
    net_name = net.__class__.__name__

    # 2. Load Best Checkpoint
    ckpt_path, _ = get_best_checkpoint(
        [cfg.OUTPUT_DIR, cfg.CHECKPOINT_DIR], name=net_name)
    
    assert ckpt_path, "No checkpoint found! Cannot run inference."
    print(f"Loading best checkpoint: {ckpt_path}")
    
    model = SurfaceSegmentation3D.load_from_checkpoint(ckpt_path, net=net,weights_only=False)
    model.eval()
    model.to(cfg.DEVICE)

    # 3. Setup Test Dataset
    # Use DataModule just to get access to augmentation transforms easily
    temp_dm = SurfaceDataModule(cfg.TRAIN_IMAGES_DIR, cfg.TRAIN_LABELS_DIR)
    
    test_files = sorted([f.name for f in cfg.TEST_IMAGES_DIR.glob("*.tif")])
    print(f"Found {len(test_files)} test files.")
    
    test_dataset = SurfaceDataset3D(
        images_dir=cfg.TEST_IMAGES_DIR,
        labels_dir=None,
        volume_files=test_files,
        volume_shape=cfg.MODEL_INPUT_SIZE
    )

    predictions_tif = []

    # 4. Inference Loop
    print("Starting inference...")
    for image, _, frag_id in tqdm(test_dataset, desc="Processing 3D volumes"):
        # image shape: (C, D, H, W)
        
        # A. Preprocess: Move to GPU -> Resize
        image_on_device = image.to(cfg.DEVICE)
        
        # Apply validation transforms (Image only)
        # We need to wrap in dict for MONAI transforms
        processed_data = temp_dm.val_image_augments({"image": image_on_device})
        inputs_resized = processed_data["image"].unsqueeze(0) # (1, C, D, H, W)

        # B. Predict
        with torch.no_grad():
            logits = model(inputs_resized)
            # logits: (1, 2, D, H, W)
            pred_class = torch.argmax(torch.softmax(logits, dim=1), dim=1) # (1, D, H, W)
            pred_class = pred_class[0] # (D, H, W)

        # C. Postprocess: Resize back to original shape
        image_path = cfg.TEST_IMAGES_DIR / f"{frag_id}.tif"
        with tifffile.TiffFile(str(image_path)) as tif:
            original_shape = tif.series[0].shape # (D, H, W)
            
        pred_binary = pred_class.float()
        
        # Interpolate expects (B, C, D, H, W)
        pred_input_tensor = pred_binary.unsqueeze(0).unsqueeze(0)
        pred_restored = F.interpolate(
            pred_input_tensor,
            size=original_shape,
            mode='nearest'
        ).squeeze(0).squeeze(0)
        
        # Convert to numpy uint8
        pred_saved = pred_restored.byte().cpu().numpy()

        # Optional: Morphological Cleanup
        if cfg.ENABLE_POST_PROCESS:
            pred_saved = post_process_3d(pred_saved, min_size=1000, device=cfg.DEVICE)

        # D. Save
        prediction_tif_name = f"{frag_id}.tif"
        save_path = cfg.OUTPUT_DIR / prediction_tif_name
        tifffile.imwrite(str(save_path), pred_saved)
        predictions_tif.append(prediction_tif_name)

    # 5. Zip Results
    print(f"Zipping {len(predictions_tif)} files...")
    with zipfile.ZipFile('submission.zip', 'w', zipfile.ZIP_DEFLATED) as zipf:
        for filename in tqdm(predictions_tif, desc="Zipping"):
            if not os.path.exists(filename):
                continue
            zipf.write(filename)
            # Remove original file to save space
            os.remove(filename)

    print("Submission.zip created successfully.")

if __name__ == "__main__":
    main()