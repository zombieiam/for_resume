import torch
import torch.nn as nn
from tool import focal_loss, channel_isolation_loss, center_loss, sharpness_loss


class CoarseLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, outputs, gt_coords, gt_heatmap):

        heatmap_pred, pred_centers = outputs['coarse_heatmap'], outputs['coarse_centers']

        B, C, H, W = heatmap_pred.shape


        loss_focal = focal_loss(heatmap_pred, gt_heatmap).mean()

        loss_isolation = channel_isolation_loss(heatmap_pred, gt_coords)

        loss_sharpness = sharpness_loss(heatmap_pred, gt_heatmap)

        # [0,1]
        loss_center = center_loss(pred_centers, gt_coords, H, W)

        total_loss = loss_focal*1.0 + loss_isolation*0.05 + loss_center*2.0 + loss_sharpness * 0.5

        valid = (gt_coords >= 0).all(dim=-1)
        with torch.no_grad():
            rmse = 0.0
            if valid.any():
                rmse = torch.sqrt(
                    ((pred_centers[valid] - gt_coords[valid]) ** 2).sum(dim=1)
                ).mean().item()

        return total_loss, {
            "stage1/total": total_loss.item(),
            "stage1/focal": loss_focal.item(),
            "stage1/isolation": loss_isolation.item(),
            "stage1/center": loss_center.item(),
            "stage1/sharp": loss_sharpness.item(),
            "stage1/rmse": rmse
        }
class RefineLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, outputs, gt_coords):
        heatmap_pred, pred_centers, gt_heatmap = outputs['refine_heatmap'], outputs['refine_centers'], outputs['gt_heatmap_crops']

        B, C, H, W = heatmap_pred.shape

        loss_focal = focal_loss(heatmap_pred, gt_heatmap).mean()

        loss_sharpness = sharpness_loss(heatmap_pred, gt_heatmap)

        # [0,1]
        loss_center = center_loss(pred_centers, gt_coords, H, W)

        # total_loss = loss0 + loss1 + loss2
        total_loss = loss_focal * 1.0 + loss_center*2.0 + loss_sharpness * 0.5

        # 计算RMSE
        valid = (gt_coords >= 0).all(dim=-1)
        with torch.no_grad():
            # 粗网络RMSE
            rmse = 0.0
            if valid.any():
                rmse = torch.sqrt(
                    ((pred_centers[valid] - gt_coords[valid]) ** 2).sum(dim=1)
                ).mean().item()

        return total_loss, {
            "stage2/total": total_loss.item(),
            "stage2/focal": loss_focal.item(),
            "stage2/center": loss_center.item(),
            "stage2/sharp": loss_sharpness.item(),
            "stage2/rmse": rmse
        }

class FusionLoss(nn.Module):
    def __init__(self,
                 coarse_weight: float = 1.0,
                 refine_weight: float = 1.0,
                 consist_weight: float = 0.1):
        super().__init__()
        self.coarse_losser = CoarseLoss()
        self.refine_losser = RefineLoss()

        self.w_c = coarse_weight
        self.w_r = refine_weight
        self.w_cons = consist_weight

    def forward(self, outputs, gt_coords, gt_heatmap):

        coarse_total, coarse_dict = self.coarse_losser(
            outputs, gt_coords, gt_heatmap)

        refine_total, refine_dict = self.refine_losser(
            outputs, gt_coords)

        consist_loss = 0.0
        if self.w_cons > 0:
            coarse_ctr = outputs['coarse_centers']          # (B, K, 2)
            refine_ctr = outputs['refine_centers']          # (B, K, 2)
            valid_mask = (gt_coords >= 0).all(dim=-1)       # 只算有监督的关键点
            if valid_mask.any():
                diff = (coarse_ctr - refine_ctr)[valid_mask]
                consist_loss = (diff ** 2).sum(dim=1).mean()

        total = (self.w_c * coarse_total +
                 self.w_r * refine_total +
                 self.w_cons * consist_loss)

        log_dict = {
            "stage3/total": total.item(),
            "stage3/coarse": coarse_total.item(),
            "stage3/refine": refine_total.item(),
            "stage3/consist": consist_loss.item() if isinstance(consist_loss, torch.Tensor) else consist_loss,
        }
        return total, log_dict