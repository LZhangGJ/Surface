import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Dict

from monai.losses import DiceCELoss, TverskyLoss, HausdorffDTLoss

# 如果你要用 MaskedLoss（你之前要的 ignore mask 版本 HD）
try:
    from monai.losses import MaskedLoss
except ImportError:
    from monai.losses.spatial_mask import MaskedLoss


class SurfaceSegmentation3D(pl.LightningModule):
    """3D Surface Segmentation using a custom network."""

    def __init__(
        self,
        net: nn.Module,
        out_channels: int = 3,
        spatial_dims: int = 3,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-4,
        ignore_index_val: int = 2,
        hd_weight: float = 0.1,
        max_epochs: int = 100,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["net"])
        self.net_module = net

        self.criterion_tversky = TverskyLoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
            alpha=0.7,
            beta=0.3
        )
        self.criterion_dice_ce = DiceCELoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
        )

        # HausdorffDTLoss（如果你要 ignore=2，必须用 MaskedLoss 包起来）
        self.criterion_hd = HausdorffDTLoss(
            softmax=True,
            include_background=False,
        )
        self.criterion_hd_masked = MaskedLoss(self.criterion_hd)
        self.hd_weight = hd_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net_module(x)

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss excluding class 2 (unlabeled)."""
        # targets shape: (B, 1, D, H, W)
        mask = (targets != self.hparams.ignore_index_val)

        # Prepare targets for One-Hot Encoding
        targets_sq = targets.squeeze(1)
        targets_clean = torch.where(mask.squeeze(1), targets_sq, torch.tensor(0, device=targets.device))

        # One-Hot Encode
        targets_onehot = torch.nn.functional.one_hot(
            targets_clean.long(),
            num_classes=self.hparams.out_channels
        ).float()

        if self.hparams.spatial_dims == 3:
            targets_onehot = targets_onehot.permute(0, 4, 1, 2, 3)
        else:
            targets_onehot = targets_onehot.permute(0, 3, 1, 2)

        # Mask One-Hot Targets
        targets_masked_ohe = targets_onehot * mask.half()

        loss_tversky = self.criterion_tversky(logits, targets_masked_ohe)
        loss_dice_ce = self.criterion_dice_ce(logits, targets_masked_ohe)

        # 追加：HD loss（不改你上面那段逻辑，只在后面用 MaskedLoss 来“忽略 label=2 区域”）
        '''
        loss_hd = self.criterion_hd_masked(
            logits,
            targets_onehot,      # 交给 MaskedLoss 统一 mask
            mask=mask.float()
        )
        '''

        return loss_tversky + loss_dice_ce #+ self.hd_weight * loss_hd

    def _compute_metrics(self, preds_logits: torch.Tensor, targets_class_indices: torch.Tensor) -> dict:
        preds_proba = torch.softmax(preds_logits, dim=1)
        preds_hard = torch.argmax(preds_proba, dim=1, keepdim=True)
        valid_mask = (targets_class_indices != self.hparams.ignore_index_val).float()
        num_classes = preds_logits.shape[1]
        dice_scores_per_class = []

        for i in range(num_classes):
            pred_class_i = (preds_hard == i).float()
            target_class_i = (targets_class_indices == i).float()

            pred_class_i_valid = pred_class_i * valid_mask
            target_class_i_valid = target_class_i * valid_mask

            intersection = (pred_class_i_valid * target_class_i_valid).sum()
            union_sum_dice = pred_class_i_valid.sum() + target_class_i_valid.sum()
            dice = (2 * intersection + 1e-8) / (union_sum_dice + 1e-8)
            dice_scores_per_class.append(dice)

        mean_dice = torch.mean(torch.stack(dice_scores_per_class))
        return {"dice": mean_dice}

    def training_step(self, batch, batch_idx):
        inputs, targets, _ = batch
        logits = self(inputs)
        loss = self._compute_loss(logits, targets)
        metrics = self._compute_metrics(logits, targets)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_dice", metrics["dice"], on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, targets, _ = batch
        logits = self(inputs)
        loss = self._compute_loss(logits, targets)
        metrics = self._compute_metrics(logits, targets)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_dice", metrics["dice"], on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        t_max = self.trainer.max_epochs if self.trainer else self.hparams.max_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

    def predict_step(self, batch, batch_idx) -> Dict:
        inputs, _, frag_id = batch
        logits = self(inputs)
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1)
        return {"prediction": pred_class, "fragment_id": frag_id}
