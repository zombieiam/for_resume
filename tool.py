import torch
import torch.nn.functional as F
import numpy as np


def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    pred = torch.clamp(pred, 1e-7, 1 - 1e-7)
    bce = - (alpha * target * torch.log(pred) +
             (1 - alpha) * (1 - target) * torch.log(1 - pred))
    pt = torch.exp(-bce)
    return (1 - pt) ** gamma * bce

def sharpness_loss(heatmap_pred, gt_heatmap, lambda_height=0.5, lambda_var=0.2):
    peak_values = heatmap_pred.amax(dim=(-2, -1), keepdim=True)  # [B, C, 1, 1]

    mask_has_target = (gt_heatmap.amax(dim=(-2, -1), keepdim=True) > 0.1)
    height_loss = (1.0 - peak_values) ** 2
    height_loss = height_loss * mask_has_target.float()
    height_loss = height_loss.mean()
    B, C, H, W = heatmap_pred.shape
    var_loss = 0.0
    if lambda_var > 0:

        for b in range(B):
            for c in range(C):
                if gt_heatmap[b, c].max() < 0.1:
                    continue

                yy, xx = torch.where(gt_heatmap[b, c] > 0.5 * gt_heatmap[b, c].max())
                if len(yy) == 0:
                    continue

                cy = yy.float().mean().long()
                cx = xx.float().mean().long()

                half = 2
                y1, y2 = max(0, cy - half), min(H, cy + half + 1)
                x1, x2 = max(0, cx - half), min(W, cx + half + 1)
                patch = heatmap_pred[b, c, y1:y2, x1:x2]
                if patch.numel() > 4:
                    var = patch.var()
                    var_loss += var

        var_loss = var_loss / max(1, B * C)

    return lambda_height * height_loss + lambda_var * var_loss

def center_loss(pred_centers, gt_coords, H, W):
    device = pred_centers.device

    pred_norm = pred_centers / torch.tensor([W - 1.0, H - 1.0], device=device)
    gt_norm = gt_coords / torch.tensor([W - 1.0, H - 1.0], device=device)
    valid = (gt_coords >= 0).all(dim=-1)  # (B,6)
    if valid.any():
        loss = F.smooth_l1_loss(pred_norm[valid], gt_norm[valid], beta=0.01, reduction='mean')
    else:
        loss = torch.tensor(0.0, device=device)

    return loss

def channel_isolation_loss(heatmap_pred, gt_coords, sigma=0.6):
    B, C, H, W = heatmap_pred.shape
    device = heatmap_pred.device
    loss = 0.0
    heatmap_softmax = F.softmax(heatmap_pred.view(B, C, -1) * 5, dim=1).view(B, C, H, W)

    y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device),
                                    torch.arange(W, device=device), indexing='ij')

    for b in range(B):
        for c in range(C):
            gx, gy = gt_coords[b, c]
            if gx < 0 or gy < 0:
                continue

            dist = ((x_grid - gx) ** 2 + (y_grid - gy) ** 2)
            pos_mask = (dist <= (8.0 ** 2)).float()
            gauss_weight = torch.exp(-dist / (2.0 * sigma ** 2)) * pos_mask

            if gauss_weight.sum() == 0:
                continue

            pos_loss = F.binary_cross_entropy(
                heatmap_softmax[b, c] * gauss_weight,
                gauss_weight
            )

            other_channels = torch.cat([heatmap_softmax[b, :c], heatmap_softmax[b, c + 1:]], dim=0)
            neg_loss = (other_channels * gauss_weight).sum() / (gauss_weight.sum() + 1e-8)

            loss += pos_loss + 0.8 * neg_loss

    return loss / (B * C)

def unified_extract_crops(tensor, centers, crop_size, mode='bilinear'):

    B, C, H, W = tensor.shape
    num_points = centers.shape[1]
    device = tensor.device

    crops = torch.zeros(B, num_points, C, crop_size, crop_size, device=device)

    # 创建归一化的采样网格
    y_coords, x_coords = torch.meshgrid(
        torch.linspace(-1, 1, crop_size, device=device),
        torch.linspace(-1, 1, crop_size, device=device),
        indexing='ij'
    )

    for b in range(B):
        for point_idx in range(num_points):
            cx, cy = centers[b, point_idx]

            if cx < 0 or cy < 0 or cx >= W or cy >= H:
                continue

            sample_x = (x_coords * (crop_size / 2) + cx) / (W - 1) * 2 - 1
            sample_y = (y_coords * (crop_size / 2) + cy) / (H - 1) * 2 - 1

            sample_grid = torch.stack([sample_x, sample_y], dim=-1).unsqueeze(0)

            crop = F.grid_sample(
                tensor[b:b + 1],
                sample_grid,
                mode=mode,
                align_corners=True,
                padding_mode='zeros'
            )

            crops[b, point_idx] = crop[0]

    return crops

def single_channel_peak_detection(heatmap: torch.Tensor) -> torch.Tensor:
    B, C, H, W = heatmap.shape
    device = heatmap.device
    heatmap_flat = heatmap.view(B, C, -1)
    max_vals, max_indices = torch.max(heatmap_flat, dim=-1)

    y_coarse = (max_indices // W).float()
    x_coarse = (max_indices % W).float()


    y0 = torch.clamp(y_coarse - 1, 0, H - 3).long()
    x0 = torch.clamp(x_coarse - 1, 0, W - 3).long()


    batch_idx = torch.arange(B, device=device)[:, None, None, None].expand(B, C, 3, 3)
    channel_idx = torch.arange(C, device=device)[None, :, None, None].expand(B, C, 3, 3)

    y_idx = y0[:, :, None, None] + torch.arange(3, device=device)[None, None, :, None]
    x_idx = x0[:, :, None, None] + torch.arange(3, device=device)[None, None, None, :]

    patches = heatmap[batch_idx, channel_idx, y_idx, x_idx]

    dx = 0.5 * (patches[:, :, 1, 2] - patches[:, :, 1, 0])
    dxx = patches[:, :, 1, 2] + patches[:, :, 1, 0] - 2 * patches[:, :, 1, 1]
    dy = 0.5 * (patches[:, :, 2, 1] - patches[:, :, 0, 1])
    dyy = patches[:, :, 2, 1] + patches[:, :, 0, 1] - 2 * patches[:, :, 1, 1]

    offset_x = torch.where(dxx.abs() > 1e-8, -dx / dxx, torch.zeros_like(dx))
    offset_y = torch.where(dyy.abs() > 1e-8, -dy / dyy, torch.zeros_like(dy))

    sub_x = x_coarse + offset_x
    sub_y = y_coarse + offset_y

    return torch.stack([sub_x, sub_y], dim=-1)

def show_batch(batch, epoch=1):
    # ==================== 可视化第一个batch的第一个样本 ====================
    import matplotlib.pyplot as plt
    import os
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    # 获取第一个样本
    sample_idx = 0
    image = batch['image'][sample_idx]  # (C,H,W)
    heatmap = batch['heatmap'][sample_idx]  # (6,H,W)
    coords = batch['coordinates'][sample_idx]  # (6, 2)

    # 转换为numpy并调整维度
    image_np = image.permute(1, 2, 0).numpy()  # (H,W,C)
    heatmap_np = heatmap.numpy()  # (6,H,W)

    # 创建可视化
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. 原图
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    # 2. 掩码
    axes[0, 1].set_title('Mask')
    axes[0, 1].axis('off')

    # 3. 所有热图的叠加
    combined_heatmap = np.max(heatmap_np, axis=0)
    axes[0, 2].imshow(combined_heatmap, cmap='hot')
    axes[0, 2].set_title('Combined Heatmap (All Circles)')
    axes[0, 2].axis('off')

    # 5. 原图 + 热图叠加
    overlay_heatmap = image_np.copy()
    heatmap_alpha = np.clip(combined_heatmap * 0.7, 0, 1)  # 透明度控制
    for c in range(3):
        overlay_heatmap[:, :, c] = (1 - heatmap_alpha) * overlay_heatmap[:, :, c] + \
                                   heatmap_alpha * combined_heatmap
    axes[1, 1].imshow(overlay_heatmap)
    axes[1, 1].set_title('Image + Heatmap Overlay')
    axes[1, 1].axis('off')

    # 6. 原图 + 圆心位置
    axes[1, 2].imshow(image_np)

    # 为每个圆找到热图峰值位置（近似圆心）
    circle_colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                     (1, 1, 0), (1, 0, 1), (0, 1, 1)]  # 不同颜色
    circle_labels = ["左上(0)", "左中(1)", "左下(2)", "右上(3)", "右中(4)", "右下(5)"]

    for circle_idx in range(6):
        circle_heatmap = heatmap_np[circle_idx]
        if np.max(circle_heatmap) > 0.1:  # 如果检测到圆
            # 找到热图峰值位置
            max_pos = np.unravel_index(np.argmax(circle_heatmap), circle_heatmap.shape)
            y, x = max_pos

            # 在图像上绘制圆心
            color = circle_colors[circle_idx]
            axes[1, 2].scatter(x, y, c=[color], s=50, marker='+', linewidth=2)

    axes[1, 2].set_title('Image + Circle Centers (GT=圆圈, Heatmap=十字)')
    axes[1, 2].axis('off')

    plt.tight_layout()

    # 保存可视化结果
    os.makedirs('debug_visualization', exist_ok=True)
    plt.savefig(f'debug_visualization/epoch_{epoch}_batch_0_sample_0.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"可视化已保存: debug_visualization/epoch_{epoch}_batch_0_sample_0.png")

    # 打印坐标信息
    print("圆心坐标 (通道顺序 0-5):")
    for i in range(6):
        x, y = coords[i].numpy()
        if x >= 0 and y >= 0:
            print(f"  通道{i} ({circle_labels[i]}): ({x:.2f}, {y:.2f})")
        else:
            print(f"  通道{i} ({circle_labels[i]}): 无效坐标")