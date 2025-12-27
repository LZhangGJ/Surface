import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.exceptions import MisconfigurationException

from monai.networks.nets import SwinUNETR

from dataset import SurfaceDataModule
from model import SurfaceSegmentation3D
from utils import get_best_checkpoint


def parse_args():
    p = argparse.ArgumentParser("Vesuvius Surface Detection - Train")

    # ---- Data paths ----
    p.add_argument("--train_images_dir", type=Path, default=Path("npzs/train_images"))
    p.add_argument("--train_labels_dir", type=Path, default=Path("npzs/train_labels"))
    p.add_argument("--checkpoint_dir", type=Path, default=Path("vesuvius-surface-detection-3d-checkpoints/pytorch/default/4"))

    # ---- Output/logging ----
    p.add_argument("--output_dir", type=Path, default=Path("./ckpt/swin160_raw"))
    p.add_argument("--experiment_name", type=str, default="SwinUNETR")

    # ---- Model params ----
    p.add_argument("--use_net", type=str, default=r"swinunetr", help="model architecture to use")

    p.add_argument("--model_input_size", type=int, nargs=3, default=[160, 160, 160],
                   help="(D H W)")
    p.add_argument("--in_channels", type=int, default=1)
    p.add_argument("--out_channels", type=int, default=3, help="e.g. 3 = [bg, fg, ignore]")
    p.add_argument("--spatial_dims", type=int, default=3)

    # SwinUNETR params
    p.add_argument("--feature_size", type=int, default=48)
    p.add_argument("--use_v2", action="store_true", default=True)
    p.add_argument("--drop_rate", type=float, default=0.2)
    p.add_argument("--attn_drop_rate", type=float, default=0.2)
    p.add_argument("--dropout_path_rate", type=float, default=0.2)

    # ---- Training params ----
    p.add_argument("--max_epochs", type=int, default=100)
    p.add_argument("--learning_rate", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--precision", type=str, default="32-true")
    p.add_argument("--accumulate_grad_batches", type=int, default=18)
    p.add_argument("--gradient_clip_val", type=float, default=1.0)

    # ---- Ignore label / HD loss ----
    p.add_argument("--ignore_index_val", type=int, default=2)
    p.add_argument("--hd_weight", type=float, default=0.1)

    # ---- Resume ----
    p.add_argument("--resume", action="store_true", help="resume from best checkpoint found in output_dir/checkpoint_dir")

    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Data
    datamodule = SurfaceDataModule(
        train_images_dir=args.train_images_dir,
        train_labels_dir=args.train_labels_dir,
        volume_shape=tuple(args.model_input_size),
        num_workers=args.num_workers
    )

    # 2) Net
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

    # 3) Lightning module
    model = SurfaceSegmentation3D(
        net=net,
        out_channels=args.out_channels,
        spatial_dims=args.spatial_dims,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        ignore_index_val=args.ignore_index_val,
        hd_weight=args.hd_weight,
        max_epochs=args.max_epochs,  # 给 scheduler fallback 用（见 model.py）
    )

    # 4) Resume checkpoint (optional)
    ckpt_path = None
    if args.resume:
        ckpt_path, ckpt_score = get_best_checkpoint([args.output_dir, args.checkpoint_dir], name=net_name)

    # 5) Callbacks / Logger
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir,
        filename=net_name + "-{epoch:02d}-{val_dice:.4f}",
        monitor="val_dice",
        mode="max",
        save_top_k=3,
        verbose=True
    )
    early_stop_callback = EarlyStopping(
        monitor="val_dice",
        patience=10,
        mode="max",
        verbose=True
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    csv_logger = CSVLogger(save_dir=str(args.output_dir), name=args.experiment_name)

    # 6) Trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices="auto",
        logger=csv_logger,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        precision=args.precision,
        log_every_n_steps=1,
        enable_progress_bar=True,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
    )

    # 7) Fit
    print("Starting training...")
    try:
        trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
    except MisconfigurationException as ex:
        print(f"Configuration error: {ex}")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
