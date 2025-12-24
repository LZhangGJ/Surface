import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.exceptions import MisconfigurationException
from monai.networks.nets import SwinUNETR

import config as cfg
from dataset import SurfaceDataModule
from model import SurfaceSegmentation3D
from utils import get_best_checkpoint

def main():
    # 1. Setup Data
    datamodule = SurfaceDataModule(
        train_images_dir=cfg.TRAIN_IMAGES_DIR,
        train_labels_dir=cfg.TRAIN_LABELS_DIR,
        volume_shape=cfg.MODEL_INPUT_SIZE,
        num_workers=cfg.NUM_WORKERS
    )

    # 2. Setup Model Architecture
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

    # 3. Setup Lightning System
    model = SurfaceSegmentation3D(net=net)

    # 4. Checkpoint Loading (if resuming)
    ckpt_path, ckpt_score = get_best_checkpoint(
        [cfg.OUTPUT_DIR, cfg.CHECKPOINT_DIR], name=net_name)
    
    # 5. Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.OUTPUT_DIR,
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
    csv_logger = CSVLogger(save_dir=cfg.OUTPUT_DIR)

    # 6. Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.MAX_EPOCHS,
        accelerator="auto",
        devices="auto",
        logger=csv_logger,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        precision="16-mixed",
        log_every_n_steps=1,
        enable_progress_bar=True,
        accumulate_grad_batches=18,
        gradient_clip_val=1.0, 
    )

    # 7. Start Training
    print("Starting training...")
    try:
        trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
    except MisconfigurationException as ex:
        print(f"Configuration error: {ex}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()