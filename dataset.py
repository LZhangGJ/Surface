import random
import tifffile
import numpy as np
import torch
from pathlib import Path
from typing import Tuple, Optional, List
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from monai import transforms as MT
import config as cfg

def custom_collate(batch):
    """Custom collate to handle variable size 3D volumes.
    Returns a list of items instead of stacking them, allowing GPU resizing later.
    """
    return batch

class SurfaceDataset3D(Dataset):
    """3D Surface Detection Dataset.
    Supports .tif, .npy, .npz formats.
    """

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Optional[Path],
        volume_files: Optional[List[str]] = None,
        volume_shape: Tuple[int, int, int] = cfg.MODEL_INPUT_SIZE, 
    ):
        super().__init__()
        self.images_dir = images_dir
        # Ensure labels_dir is a Path to prevent errors in _load_from_raw
        self.labels_dir = labels_dir if labels_dir is not None else Path("__no_label__")
        self.volume_files = volume_files
        self.volume_shape = volume_shape

        # Validate and populate volume_files
        self._prepare_volume_files()

    def _prepare_volume_files(self):
        """Validate and index provided volumes, updating self.volume_files."""
        if self.volume_files is None:
             print(f"No volume files specified. Scanning {self.images_dir}...")
             # Priority: npy > npz > tif
             extensions = [".npy", ".npz", ".tif"]
             self.volume_files = []
             for ext in extensions:
                 # glob returns full paths, we just want filenames
                 files = sorted([p.name for p in self.images_dir.glob(f"*{ext}")])
                 self.volume_files.extend(files)

        valid_files = []
        for filename in self.volume_files:
            image_path = self.images_dir / filename
            if not image_path.exists():
                print(f"Warning: {image_path} not found, skipping.")
                continue
            valid_files.append(filename)

        self.volume_files = valid_files

    def __len__(self) -> int:
        return len(self.volume_files)

    def __getitem__(self, idx: int):
        filename = self.volume_files[idx]
        # Load raw data -> (D, H, W)
        image, mask = self._load_from_raw(filename)
        
        # Optimization: Convert directly to Tensor -> float16 -> Scale -> Add channel dim
        image_t = torch.from_numpy(image).half().div_(255.0).unsqueeze(0)

        # Handle Mask
        if mask is not None:
             mask_t = torch.from_numpy(mask).long().unsqueeze(0)
        else:
             # Return dummy mask for test set (class 2 is ignored in loss)
             mask_t = torch.full_like(image_t, 2, dtype=torch.long)

        # Return fragment ID (filename without extension) for prediction grouping
        frag_id = Path(filename).stem
        return image_t, mask_t, frag_id

    def _load_file(self, path: Path) -> np.ndarray:
        """Helper to load generic file formats."""
        if path.suffix == ".npy":
            return np.load(str(path))
        if path.suffix == ".npz":
            data = np.load(str(path))
            return data[list(data.files)[0]]
        # Original dataset format
        return tifffile.imread(str(path))

    def _load_from_raw(
        self,
        volume_file: str,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Helper to load image and mask from raw files."""
        # Load from disk
        image_path = self.images_dir / volume_file
        image_volume = self._load_file(image_path)

        label_volume = None
        label_path = self.labels_dir / volume_file
        if label_path.exists():
            label_volume = self._load_file(label_path)

        return image_volume, label_volume

class SurfaceDataModule(pl.LightningDataModule):
    """Lightning DataModule for Surface Detection.
    Uses MONAI 3D augmentations on GPU with dynamic resizing.
    """

    def __init__(
        self,
        train_images_dir: Path,
        train_labels_dir: Path,
        volume_shape: Tuple[int, int, int] = cfg.MODEL_INPUT_SIZE,
        val_split: float = 0.2,
        batch_size: int = cfg.BATCH_SIZE,
        num_workers: int = cfg.NUM_WORKERS
    ):
        super().__init__()
        self.save_hyperparameters()

        # Will be set in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

        # Define GPU-based augmentations using MONAI
        self.gpu_augments = MT.Compose([
            MT.Resized(keys=["image", "label"], spatial_size=volume_shape, mode=["trilinear", "nearest"]),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            MT.RandRotated(keys=["image", "label"], range_x=0.1, range_y=0.1, range_z=0.1, prob=0.3, keep_size=True, mode=["bilinear", "nearest"]),
            MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
        ])
        
        # Validation transforms: Just Resize
        self.val_augments = MT.Compose([
            MT.Resized(keys=["image", "label"], spatial_size=volume_shape, mode=["trilinear", "nearest"])
        ])
        
        # Validation transforms for Image ONLY (for test set)
        self.val_image_augments = MT.Compose([
            MT.Resized(keys=["image"], spatial_size=volume_shape, mode=["trilinear"])
        ])

    def setup(self, stage: Optional[str] = None):
        """Setup datasets for different stages."""
        print(f"\nSetting up training data...")

        # Get all available training files
        extensions = [".npy", ".npz", ".tif"]
        all_files = []
        for ext in extensions:
             files = sorted([f.name for f in self.hparams.train_images_dir.glob(f"*{ext}")])
             all_files.extend(files)

        if not all_files:
            raise RuntimeError(f"No volume files found in {self.hparams.train_images_dir}. Check your data path.")

        # Shuffle for random split
        random.seed(42)
        random.shuffle(all_files)
        # Split into train/val
        split_idx = int(len(all_files) * (1 - self.hparams.val_split))
        train_files = all_files[:split_idx]
        val_files = all_files[split_idx:]

        print(f"Total files: {len(all_files)}")
        print(f"Train files: {len(train_files)}")
        print(f"Val files: {len(val_files)}")

        # Create train dataset
        self.train_dataset = SurfaceDataset3D(
            images_dir=self.hparams.train_images_dir,
            labels_dir=self.hparams.train_labels_dir,
            volume_files=train_files,
            volume_shape=self.hparams.volume_shape
        )
        # Create validation dataset
        self.val_dataset = SurfaceDataset3D(
            images_dir=self.hparams.train_images_dir,
            labels_dir=self.hparams.train_labels_dir,
            volume_files=val_files,
            volume_shape=self.hparams.volume_shape
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=bool(self.hparams.num_workers > 0),
            collate_fn=custom_collate
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            persistent_workers=bool(self.hparams.num_workers > 0),
            collate_fn=custom_collate
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        """Apply MONAI GPU-accelerated 3D augmentations to the batch."""
        if not isinstance(batch, list):
            return super().on_after_batch_transfer(batch, dataloader_idx)

        x_list, y_list, frag_ids = [], [], []
        # Use root_device from trainer
        device = self.trainer.strategy.root_device if self.trainer else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        transforms = self.gpu_augments if self.trainer.training else self.val_augments

        for item in batch:
            x, y, frag_id = item
            # Explicitly move to GPU before MONAI transforms
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            data = {"image": x, "label": y}
            data = transforms(data)

            x_list.append(data["image"])
            y_list.append(data["label"])
            frag_ids.append(frag_id)

        return torch.stack(x_list), torch.stack(y_list), frag_ids