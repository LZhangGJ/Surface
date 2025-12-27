import os
import zipfile
from pathlib import Path

import tifffile
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from monai.networks.nets import SwinUNETR

from dataset import SurfaceDataModule, SurfaceDataset3D
from model import SurfaceSegmentation3D
from utils import get_best_checkpoint, post_process_3d


def parse_args():
    import argparse
    p = argparse.ArgumentParser("Vesuvius Surface Detection - Inference")

    # ---- Paths ----
    p.add_argument("--train_images_dir", type=Path, default=Path("npzs/train_images"))
    p.add_argument("--train_labels_dir", type=Path, default=Path("npzs/train_labels"))
    p.add_argument("--test_images_dir", type=Path, default=Path("test_images"))
    p.add_argument("--output_dir", type=Path, default=Path("./ckpt/swin160_raw"))
    p.add_argument("--checkpoint_dir", type=Path, default=Path("vesuvius-surface-detection-3d-checkpoints/pytorch/default/4"))

    # ---- Model ----
    p.add_argument("--use_net", type=str, default=r"swinunetr", help="model architecture to use")

    p.add_argument("--model_input_size", type=int, nargs=3, default=[160, 160, 160], help="(D H W)")
    p.add_argument("--in_channels", type=int, default=1)
    p.add_argument("--out_channels", type=int, default=3)
    p.add_argument("--feature_size", type=int, default=48)
    p.add_argument("--use_v2", action="store_true", default=True)
    p.add_argument("--drop_rate", type=float, default=0.2)
    p.add_argument("--attn_drop_rate", type=float, default=0.2)
    p.add_argument("--dropout_path_rate", type=float, default=0.2)

    # ---- Runtime ----
    p.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--enable_post_process", action="store_true", default=False)
    p.add_argument("--min_size", type=int, default=1000, help="post_process_3d min_size")

    # ---- Checkpoint selection ----
    p.add_argument("--ckpt_path", type=Path, default=None,
                   help="If given, use this checkpoint directly. Otherwise, use get_best_checkpoint() from output_dir/checkpoint_dir.")
    p.add_argument("--submission_name", type=str, default="submission.zip")

    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Model architecture
    if args.use_net.lower() == "swinunetr":
        net = SwinUNETR(
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            feature_size=args.feature_size,
            use_v2=args.use_v2,
            drop_rate=args.drop_rate,
            attn_drop_rate=args.attn_drop_rate,
            dropout_path_rate=args.dropout_path_rate,
        )
    elif args.use_net.lower() == "unetr":
        from monai.networks.nets import UNETR
        net = UNETR(
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            img_size=tuple(args.model_input_size),
            feature_size=args.feature_size,
        )
    elif args.use_net.lower() == "vnet":
        from monai.networks.nets import VNet
        net = VNet(
            spatial_dims=3,
            in_channels=args.in_channels,
            out_channels=args.out_channels,
        )

        
    elif args.use_net.lower() == "dynunet":
        from monai.networks.nets import DynUNet
        net = DynUNet(
            spatial_dims=3,
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            
        )       
    net_name = net.__class__.__name__

    # 2) Load checkpoint
    ckpt_path = args.ckpt_path
    if ckpt_path is None:
        ckpt_path, _ = get_best_checkpoint([args.output_dir, args.checkpoint_dir], name=net_name)

    assert ckpt_path, "No checkpoint found! Cannot run inference."
    print(f"Loading best checkpoint: {ckpt_path}")

    model = SurfaceSegmentation3D.load_from_checkpoint(str(ckpt_path), net=net, weights_only=False)
    model.eval()
    model.to(args.device)

    # 3) Setup Test Dataset (only for val transforms)
    temp_dm = SurfaceDataModule(args.train_images_dir, args.train_labels_dir)

    test_files = sorted([f.name for f in args.test_images_dir.glob("*.tif")])
    print(f"Found {len(test_files)} test files in {args.test_images_dir}.")

    test_dataset = SurfaceDataset3D(
        images_dir=args.test_images_dir,
        labels_dir=None,
        volume_files=test_files,
        volume_shape=tuple(args.model_input_size)
    )

    saved_paths = []

    # 4) Inference Loop
    print("Starting inference...")
    for image, _, frag_id in tqdm(test_dataset, desc="Processing 3D volumes"):
        # image shape: (C, D, H, W)

        # A) preprocess -> resize
        image_on_device = image.to(args.device)
        processed_data = temp_dm.val_image_augments({"image": image_on_device})
        inputs_resized = processed_data["image"].unsqueeze(0)  # (1, C, D, H, W)

        # B) predict
        with torch.no_grad():
            logits = model(inputs_resized)
            pred_class = torch.argmax(torch.softmax(logits, dim=1), dim=1)[0]  # (D,H,W)

        # C) restore to original shape
        image_path = args.test_images_dir / f"{frag_id}.tif"
        with tifffile.TiffFile(str(image_path)) as tif:
            original_shape = tif.series[0].shape  # (D, H, W)

        pred_binary = pred_class.float()
        pred_input_tensor = pred_binary.unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)
        pred_restored = F.interpolate(
            pred_input_tensor,
            size=original_shape,
            mode="nearest"
        ).squeeze(0).squeeze(0)

        pred_saved = pred_restored.byte().cpu().numpy()

        # Optional postprocess
        if args.enable_post_process:
            pred_saved = post_process_3d(pred_saved, min_size=args.min_size, device=args.device)

        # D) save tif (到 output_dir)
        save_path = args.output_dir / f"{frag_id}.tif"
        tifffile.imwrite(str(save_path), pred_saved)
        saved_paths.append(save_path)

    # 5) Zip results
    zip_path = Path(args.submission_name)
    print(f"Zipping {len(saved_paths)} files -> {zip_path} ...")

    with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zipf:
        for pth in tqdm(saved_paths, desc="Zipping"):
            if not pth.exists():
                continue
            # arcname: zip 里只保留文件名，不带目录
            zipf.write(str(pth), arcname=pth.name)

    print(f"{zip_path} created successfully.")
    print(f"Predictions saved under: {args.output_dir}")


if __name__ == "__main__":
    main()
