import torch

import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import time
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import os

# 导入你的模型和数据集
from model import TwoStageMultiScaleResidualModel  # 你原来的模型，改成6类
from data_loading import VibrationCircleDataset
from loss import CoarseLoss, RefineLoss, FusionLoss

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

@torch.no_grad()
def validate(model, val_loader, device,loss_module, stage='coarse'):
    model.eval()
    total_loss = 0
    center_coarse_errors = []
    center_refine_errors = []

    pbar = tqdm(val_loader, desc="Validating", leave=False)

    for batch in pbar:
        images = batch["image"].to(device)
        gt_heatmap = batch["heatmap"].to(device)
        gt_coords = batch["coordinates"].to(device)  # (B,6,2)


        if stage == 'coarse':
            outputs = model(images, gt_heatmap, coarse_train=True)
            pred_centers = outputs['coarse_centers']
            loss, loss_dict = loss_module(outputs, gt_coords, gt_heatmap)
            total_loss += loss.item()

            valid = (gt_coords >= 0).all(dim=-1)
            if valid.any():
                err_coarse = torch.norm(pred_centers[valid] - gt_coords[valid], dim=-1)
                center_coarse_errors.extend(err_coarse.cpu().numpy())

            avg_loss = total_loss / len(val_loader)
            center_coarse_rmse = np.sqrt(np.mean(center_coarse_errors)) if center_coarse_errors else 999.0

            return {
                "val_loss": avg_loss,
                "center_coarse_rmse_px": center_coarse_rmse,
                "n_samples": len(err_coarse)
            }
        else:
            outputs = model(images, gt_heatmap, coarse_train=False)
            pred_coarse_centers = outputs['coarse_centers']
            pred_refine_centers = outputs['refine_centers']
            loss, loss_dict = loss_module(outputs, gt_coords)
            total_loss += loss.item()

            valid = (gt_coords >= 0).all(dim=-1)
            if valid.any():
                err_coarse = torch.norm(pred_coarse_centers[valid] - gt_coords[valid], dim=-1)
                err_refine = torch.norm(pred_refine_centers[valid] - gt_coords[valid], dim=-1)
                center_coarse_errors.extend(err_coarse.cpu().numpy())
                center_refine_errors.extend(err_refine.cpu().numpy())

            avg_loss = total_loss / len(val_loader)
            center_coarse_rmse = np.sqrt(np.mean(center_coarse_errors)) if center_coarse_errors else 999.0
            center_refine_rmse = np.sqrt(np.mean(center_refine_errors)) if center_refine_errors else 999.0

            return {
                "val_loss": avg_loss,
                "center_coarse_rmse_px": center_coarse_rmse,
                "center_refine_rmse_px": center_refine_rmse,
                "n_samples": len(center_refine_errors)
            }

# ==================== 主训练循环 ====================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    from datetime import datetime
    run_id = datetime.now().strftime("%m%d_%H%M%S")
    tb_dir = Path("runs") / run_id
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))
    print(f"TensorBoard 日志目录: {tb_dir.resolve()}")

    # 数据集
    train_dataset = VibrationCircleDataset(data_root="../../new_output", phase="train", strong_aug=True, fixed_seed=42)
    val_dataset   = VibrationCircleDataset(data_root="../../new_output", phase="val",   strong_aug=False, fixed_seed=42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        num_workers=0,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    # 模型（6类）
    model = TwoStageMultiScaleResidualModel(num_classes=6).to(device)
    model = model.to(device)

    loss_coarse_module = CoarseLoss()
    loss_refine_module = RefineLoss()
    loss_fusion_module = FusionLoss()
    optimizer = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': 1e-4}], weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    best_rmse = 999

    for param in model.coarse_net.parameters():
        param.requires_grad = True
    for refine_net in model.refine_nets:
        for param in refine_net.parameters():
            param.requires_grad = False

    for epoch in range(1, 81):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            images = batch["image"].to(device)
            gt_heatmap = batch["heatmap"].to(device)
            gt_coords = batch["coordinates"].to(device)
            optimizer.zero_grad()
            outputs = model(images, gt_heatmap, coarse_train=True)

            loss, loss_dict = loss_coarse_module(outputs, gt_coords, gt_heatmap)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # TensorBoard 记录
            for k, v in loss_dict.items():
                writer.add_scalar(f"train/{k}", v, len(train_loader) * (epoch - 1) + step)
            pbar.set_postfix({**{k: f"{v:.4f}" for k, v in loss_dict.items()}})

        # ==================== 验证 ====================
        val_metrics = validate(model, val_loader, device,loss_coarse_module, 'coarse')
        writer.add_scalar("val/loss", val_metrics["val_loss"], epoch)
        writer.add_scalar("val/center_coarse_rmse_px", val_metrics["center_coarse_rmse_px"], epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        print(f"\nEpoch {epoch} | Val Loss: {val_metrics['val_loss']:.4f} | "
              f"Center Coarse RMSE: {val_metrics['center_coarse_rmse_px']:.3f}px")

        # 早停与保存
        if val_metrics["center_coarse_rmse_px"] < best_rmse:
            best_rmse = val_metrics["center_coarse_rmse_px"]
            torch.save(model.state_dict(), "checkpoints/best_coarse_model.pth")
            print(f" New best! RMSE={best_rmse:.3f}px")

        scheduler.step(val_metrics["center_coarse_rmse_px"])

    for param in model.coarse_net.parameters():
        param.requires_grad = False
    for refine_net in model.refine_nets:
        for param in refine_net.parameters():
            param.requires_grad = True

    for epoch in range(81 , 151):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            images = batch["image"].to(device)
            gt_heatmap = batch["heatmap"].to(device)
            gt_coords = batch["coordinates"].to(device)
            optimizer.zero_grad()
            outputs = model(images,gt_heatmap, coarse_train=False)

            loss, loss_dict = loss_refine_module(outputs, gt_coords)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # TensorBoard 记录
            for k, v in loss_dict.items():
                writer.add_scalar(f"train/{k}", v, len(train_loader) * (epoch - 1) + step)
            pbar.set_postfix({**{k: f"{v:.4f}" for k, v in loss_dict.items()}})

        # ==================== 验证 ====================
        val_metrics = validate(model, val_loader, device,loss_refine_module, 'refine')
        writer.add_scalar("val/loss", val_metrics["val_loss"], epoch)
        writer.add_scalar("val/center_coarse_rmse_px", val_metrics["center_coarse_rmse_px"], epoch)
        writer.add_scalar("val/center_refine_rmse_px", val_metrics["center_refine_rmse_px"], epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        print(f"\nEpoch {epoch} | Val Loss: {val_metrics['val_loss']:.4f} | "
              f"Center Coarse RMSE: {val_metrics['center_coarse_rmse_px']:.3f}px |"
              f"Center Refine RMSE: {val_metrics['center_refine_rmse_px']:.3f}px")

        # 早停与保存
        if val_metrics["center_refine_rmse_px"] < best_rmse:
            best_rmse = val_metrics["center_refine_rmse_px"]
            torch.save(model.state_dict(), "checkpoints/best_refine_model.pth")
            print(f" New best! RMSE={best_rmse:.3f}px")

        scheduler.step(val_metrics["center_refine_rmse_px"])

    for param in model.coarse_net.parameters():
        param.requires_grad = True
    for refine_net in model.refine_nets:
        for param in refine_net.parameters():
            param.requires_grad = True
    optimizer = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': 5e-5}], weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    for epoch in range(151 , 200):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            images = batch["image"].to(device)
            gt_heatmap = batch["heatmap"].to(device)
            gt_coords = batch["coordinates"].to(device)
            optimizer.zero_grad()
            outputs = model(images,gt_heatmap, coarse_train=False)

            loss, loss_dict = loss_fusion_module(outputs, gt_coords, gt_heatmap)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # TensorBoard 记录
            for k, v in loss_dict.items():
                writer.add_scalar(f"train/{k}", v, len(train_loader) * (epoch - 1) + step)
            pbar.set_postfix({**{k: f"{v:.4f}" for k, v in loss_dict.items()}})

        # ==================== 验证 ====================
        val_metrics = validate(model, val_loader, device,loss_refine_module, 'refine')
        writer.add_scalar("val/loss", val_metrics["val_loss"], epoch)
        writer.add_scalar("val/center_coarse_rmse_px", val_metrics["center_coarse_rmse_px"], epoch)
        writer.add_scalar("val/center_refine_rmse_px", val_metrics["center_refine_rmse_px"], epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        print(f"\nEpoch {epoch} | Val Loss: {val_metrics['val_loss']:.4f} | "
              f"Center Coarse RMSE: {val_metrics['center_coarse_rmse_px']:.3f}px |"
              f"Center Refine RMSE: {val_metrics['center_refine_rmse_px']:.3f}px")

        # 早停与保存
        if val_metrics["center_refine_rmse_px"] < best_rmse:
            best_rmse = val_metrics["center_refine_rmse_px"]
            torch.save(model.state_dict(), "checkpoints/best_refine_model.pth")
            print(f" New best! RMSE={best_rmse:.3f}px")

        scheduler.step(val_metrics["center_refine_rmse_px"])

    writer.close()
    print(f"\n训练完成！最佳模型已保存，Center RMSE ≈ {val_metrics['center_refine_rmse_px']:.3f}px")

if __name__ == "__main__":
    Path("checkpoints").mkdir(exist_ok=True) #checkpoints
    main()