import torch
import torch.nn as nn
import torch.nn.functional as F
from tool import single_channel_peak_detection, unified_extract_crops

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class HeatmapUpsample(nn.Module):
    def __init__(self, in_ch, out_ch, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        self.pos_encoding = nn.Parameter(
            torch.randn(1, in_ch, scale_factor * 2, scale_factor * 2) * 0.02
        )

        self.subpixel = nn.Sequential(
            nn.Conv2d(in_ch, in_ch * (scale_factor ** 2), 3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(in_ch, out_ch, 3, padding=1)
        )

        self.skip_refine = nn.Conv2d(out_ch, out_ch, 1)

    def forward(self, x, skip=None):
        b, c, h, w = x.shape
        pos_enc = F.interpolate(self.pos_encoding, size=(h, w), mode='bilinear')
        x_pos = x * (1 + pos_enc)

        up = self.subpixel(x_pos)

        if skip is not None:
            if skip.shape[-2:] != up.shape[-2:]:
                skip = F.interpolate(skip, size=up.shape[-2:], mode='bilinear', align_corners=True)

            skip_refined = self.skip_refine(skip)
            gate = torch.sigmoid(up + skip_refined)
            up = up * gate + skip_refined * (1 - gate)

        return up

class MultiScaleDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch//2, kernel_size=5, padding=2),
            nn.BatchNorm2d(out_ch//2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch//4, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch//4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch//4, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(out_ch//4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        fused = torch.cat([b1, b2, b3], dim=1)
        return self.fusion(fused)

class ContrastEnhancement(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.background_suppress = nn.Sequential(
            nn.Conv2d(channels, max(16, channels // 4), 3, padding=1),
            nn.BatchNorm2d(max(16, channels // 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(16, channels // 4), channels, 3, padding=1),
            nn.Sigmoid()
        )

        self.foreground_enhance = nn.Sequential(
            nn.Conv2d(channels, max(16, channels // 4), 3, padding=1),
            nn.BatchNorm2d(max(16, channels // 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(16, channels // 4), channels, 3, padding=1),
            nn.Sigmoid()
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        bg_mask = self.background_suppress(x)

        fg_enhance = 1.0 + self.foreground_enhance(x)

        enhanced = x * (fg_enhance - bg_mask * 0.5)
        return F.relu(enhanced, inplace=True)

class GradientGuidedRefinement(nn.Module):
    def __init__(self, img_channels=3, heatmap_channels=6):
        super().__init__()

        self.gradient_extractor = nn.Sequential(
            nn.Conv2d(img_channels, 32, 3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(32, heatmap_channels, 3, padding=1)
        )

        self.edge_aware_fusion = nn.Sequential(
            nn.Conv2d(heatmap_channels * 2, heatmap_channels, 3, padding=1),
            nn.BatchNorm2d(heatmap_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(heatmap_channels, heatmap_channels, 1)
        )

        self.peak_gate = nn.Sequential(
            nn.Conv2d(heatmap_channels, heatmap_channels, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, heatmap, img):
        gradient_feat = self.gradient_extractor(img)

        combined = torch.cat([heatmap, gradient_feat], dim=1)
        fused = self.edge_aware_fusion(combined)

        peak_mask = self.peak_gate(heatmap)

        refined = heatmap * peak_mask + fused * (1 - peak_mask)

        return refined

class RadialNet(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()

        filters = [32, 48, 64, 92]
        # ==================== Encoder ====================

        self.enc1 = ConvBlock(3, filters[0])
        self.enhance_after_enc1 = ContrastEnhancement(filters[0])
        self.pool1 = MultiScaleDownsample(filters[0], filters[0])
        self.enc2 = ConvBlock(filters[0], filters[1])
        self.enhance_after_enc2 = ContrastEnhancement(filters[1])
        self.pool2 = MultiScaleDownsample(filters[1], filters[1])
        self.enc3 = ConvBlock(filters[1], filters[2])
        self.enhance_after_enc3 = ContrastEnhancement(filters[2])
        self.pool3 = MultiScaleDownsample(filters[2], filters[2])

        # ==================== Bottleneck ====================
        self.bottleneck = nn.Sequential(ConvBlock(filters[2], filters[3]))


        # ==================== Decoder (UNet++ nested connections) ====================
        # Level 3 -> 2
        self.up3_1 = HeatmapUpsample(filters[3], filters[2], 2)
        self.dec3_1 = ConvBlock(filters[2] * 2, filters[2])

        # Level 2 -> 1
        self.up2_1 = HeatmapUpsample(filters[3], filters[1], 2)
        self.up2_2 = HeatmapUpsample(filters[2], filters[1], 2)
        self.dec2_1 = ConvBlock(filters[1] * 3, filters[1])

        # Level 1 -> 0 (final)
        self.up1_1 = HeatmapUpsample(filters[3], filters[0], 2)
        self.up1_2 = HeatmapUpsample(filters[1], filters[0], 2)
        self.up1_3 = HeatmapUpsample(filters[2], filters[0], 2)

        # 输出头
        self.pre_fusion_attn = nn.Sequential(
            nn.Conv2d(filters[0] * 4, filters[0], 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[0], filters[0] * 4, 1),
            nn.Sigmoid()
        )
        self.heatmap_head_pre = nn.Conv2d(filters[0] * 4, num_classes, 1)

        self.heatmap_tail = GradientGuidedRefinement()


    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)  # 1/1 原始分辨率
        e1 = self.enhance_after_enc1(e1)
        e2 = self.enc2(self.pool1(e1))  # 1/2 分辨率
        e2 = self.enhance_after_enc2(e2)
        e3 = self.enc3(self.pool2(e2))  # 1/4 分辨率
        e3 = self.enhance_after_enc3(e3)

        # Bottleneck
        b = self.bottleneck(self.pool3(e3))  # 1/4 分辨率

        # Decoder with nested skip connections
        # Level 3 -> 2
        up3_1 = self.up3_1(b, e3)
        if up3_1.size() != e3.size():
            up3_1 = F.interpolate(up3_1, size=e3.shape[2:], mode='bilinear', align_corners=True)
        d3_1 = self.dec3_1(torch.cat([up3_1, e3], 1))

        # Level 2 -> 1
        up2_1 = self.up2_1(b, e2)
        up2_2 = self.up2_2(d3_1, e2)
        target_size = e2.shape[2:]
        if up2_1.size() != e2.size():
            up2_1 = F.interpolate(up2_1, size=target_size, mode='bilinear', align_corners=True)
        if up2_2.size() != e2.size():
            up2_2 = F.interpolate(up2_2, size=target_size, mode='bilinear', align_corners=True)
        d2_2 = self.dec2_1(torch.cat([up2_1, up2_2, e2], 1))

        # Level 1 -> 0 (final)
        up1_1 = self.up1_1(b, e1)
        up1_2 = self.up1_2(d2_2, e1)
        up1_3 = self.up1_3(d3_1, e1)
        target_size = e1.shape[2:]
        if up1_1.size() != e1.size():
            up1_1 = F.interpolate(up1_1, size=target_size, mode='bilinear', align_corners=True)
        if up1_2.size() != e1.size():
            up1_2 = F.interpolate(up1_2, size=target_size, mode='bilinear', align_corners=True)
        if up1_3.size() != e1.size():
            up1_3 = F.interpolate(up1_3, size=target_size, mode='bilinear', align_corners=True)

        d1_3 = torch.cat([up1_1, up1_2, up1_3, e1], 1)
        attn = self.pre_fusion_attn(d1_3)
        d1_3 = d1_3 * attn
        heatmap_pre = self.heatmap_head_pre(d1_3)

        heatmap_pre = self.heatmap_tail(heatmap_pre, x)

        heatmaps = torch.sigmoid(heatmap_pre)

        return heatmaps


class TwoStageMultiScaleResidualModel(nn.Module):
    def __init__(self, num_classes=6, crop_size=8):
        super().__init__()
        self.num_classes = num_classes
        self.crop_size = crop_size

        self.coarse_net = RadialNet(num_classes=num_classes)

        self.refine_nets = nn.ModuleList([
            RefineNet_Single()
            for _ in range(num_classes)
        ])


    def forward(self, x, gt_heatmap=None, coarse_train=False):
        coarse_heatmap = self.coarse_net(x)  # [B, 6, H, W], [B, 6, 2]
        coarse_centers = single_channel_peak_detection(coarse_heatmap)
        if coarse_train:

            return {'coarse_centers': coarse_centers, 'coarse_heatmap': coarse_heatmap}

        # 提取图像crop和粗热图crop
        image_crops = unified_extract_crops(x, coarse_centers, self.crop_size)  # [B, 6, 3, 16, 16]
        coarse_heatmap_crops = []

        # 提取粗热图crop
        for ch in range(self.num_classes):
            single_channel_heatmap = coarse_heatmap[:, ch:ch + 1]  # [B, 1, H, W]
            single_channel_centers = coarse_centers[:, ch:ch + 1]  # [B, 1, 2]
            single_crop = unified_extract_crops(single_channel_heatmap, single_channel_centers, self.crop_size)
            single_crop = single_crop.squeeze(2)  # [B, 1, 16, 16] - 修正：squeeze(2)而不是squeeze(1)
            coarse_heatmap_crops.append(single_crop)

        coarse_heatmap_crops = torch.stack(coarse_heatmap_crops, dim=1)  # [B, 6, 1, 16, 16]
        pred_heatmaps = []
        for ch in range(self.num_classes):
            channel_crops = image_crops[:, ch]  # [B, 3, 16, 16]
            coarse_crop_ch = coarse_heatmap_crops[:, ch]  # [B, 1, 16, 16]

            # 多尺度残差精修
            pred_heatmap, multi_heatmaps = self.refine_nets[ch](channel_crops, coarse_crop_ch)
            pred_heatmaps.append(pred_heatmap)

        pred_heatmaps = torch.stack(pred_heatmaps, dim=1)  # [B, 6, 16, 16]

        # 峰值检测

        pred_centers = single_channel_peak_detection(pred_heatmaps)
        pred_centers = self.decode_centers(coarse_centers, pred_centers)
        if gt_heatmap is not None:
            gt_heatmap_crops_list = []
            for ch in range(self.num_classes):
                single_channel_heatmap = gt_heatmap[:, ch:ch + 1]  # [B, 1, H, W]
                single_channel_centers = coarse_centers[:, ch:ch + 1]  # [B, 1, 2]
                single_crop = unified_extract_crops(single_channel_heatmap, single_channel_centers, self.crop_size)
                single_crop = single_crop.squeeze(2).squeeze(1)  # [B, 16, 16]
                gt_heatmap_crops_list.append(single_crop)

            gt_heatmap_crops = torch.stack(gt_heatmap_crops_list, dim=1)  # [B, 6, 16, 16]
        else:
            gt_heatmap_crops = None
        return {
            'refine_heatmap': pred_heatmaps,  # [B, 6, 16, 16]
            'refine_centers': pred_centers,   # [B, 6, 2]
            'gt_heatmap_crops': gt_heatmap_crops,  # [B, 6, 16, 16]
            'coarse_centers': coarse_centers,  # [B, 6, 2]
            'coarse_heatmap': coarse_heatmap,  # [B, 6, H, W]
            'coarse_heatmap_crops': coarse_heatmap_crops.squeeze(2),  # [B, 6, 16, 16]
            'image_crops': image_crops,  # [B, 6, 3, 16, 16]

        }

    def decode_centers(self, crop_centers, crop_coords):
        crop_center_local = (self.crop_size - 1) / 2.0
        offset = crop_coords - crop_center_local
        global_coords = crop_centers + offset
        return global_coords


class RefineNet_Single(nn.Module):
    def __init__(self, in_ch=4):
        super().__init__()
        # ---------- 特征 ----------
        self.initial = nn.Conv2d(in_ch, 64, 3, padding=1, bias=True)
        self.layer1  = ConvBlock(64, 64)                      # 16x16
        self.down    = nn.Sequential(
                            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
                            nn.BatchNorm2d(128),
                            nn.ReLU(inplace=True)
                        )                                     # 8x8
        self.layer2  = ConvBlock(128, 128)                    # 8x8
        # ---------- 粗热图skip ----------
        self.coarse_proj1 = nn.Conv2d(1, 64,  1)
        self.coarse_proj2 = nn.Conv2d(1, 128, 1)
        # ---------- 热图 & sigma 头 ----------
        self.head1  = nn.Conv2d(64,  1, 1)
        self.head2  = nn.Conv2d(128,1, 1)
        self.sigma_head1 = nn.Conv2d(64,  1, 1)
        self.sigma_head2 = nn.Conv2d(128,1, 1)
        self.up2 = nn.Sequential(
                        nn.ConvTranspose2d(1, 1, 4, stride=2, padding=1, bias=True),
                        nn.Conv2d(1, 1, 3, padding=1, bias=True)
                   )                                        # 8→16
        self.fusion_attn = nn.Sequential(
                                nn.Conv2d(2, 16, 1), nn.ReLU(inplace=True),
                                nn.Conv2d(16,2, 1), nn.Softmax(dim=1)
                           )
        self.peak_attn = nn.Sequential(nn.Conv2d(1,1,1), nn.Sigmoid())

    def sharpen(self, heat, sigma_map):
        sigma = F.softplus(sigma_map) + 0.5
        return torch.sigmoid(heat * sigma)

    # ---------- 单步前向 ----------
    def forward(self, x, coarse_heatmap):
        inp = torch.cat([x, coarse_heatmap], dim=1)          # B,4,16,16
        feat = F.relu(self.initial(inp))                     # B,64,16,16

        l1 = self.layer1(feat)
        skip1 = self.coarse_proj1(coarse_heatmap)
        l1  = l1 + skip1

        l2 = self.down(l1)                                   # B,128,8,8
        l2 = self.layer2(l2)
        skip2 = F.interpolate(coarse_heatmap, size=(4,4), mode='bilinear', align_corners=True)
        l2  = l2 + self.coarse_proj2(skip2)

        raw1 = self.head1(l1)
        raw2 = self.head2(l2)
        sig1 = self.sigma_head1(l1)
        sig2 = self.sigma_head2(l2)

        raw1 = raw1 * self.peak_attn(raw1)
        raw2 = raw2 * self.peak_attn(raw2)

        h1 = self.sharpen(raw1, sig1)                        # B,1,16,16
        h2 = self.sharpen(raw2, sig2)                        # B,1,8,8

        h2_up = self.up2(h2)                                 # B,1,16,16
        stacked = torch.cat([h1, h2_up], dim=1)              # B,2,16,16
        attn_w  = self.fusion_attn(stacked)
        final_heatmap = (stacked * attn_w).sum(dim=1)        # B,16,16
        return final_heatmap, (h1, h2)

# ==================== 使用示例 ====================
if __name__ == "__main__":

    INPUT_SHAPE = (1, 3, 448, 512)
    NUM_WARMUP = 100
    NUM_TEST = 200
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32
    # -----------------------------------------

    model = TwoStageMultiScaleResidualModel(num_classes=6).to(device, dtype)
    model.eval()

    # 让 cuDNN 自动选最优算法
    torch.backends.cudnn.benchmark = True

    dummy = torch.randn(*INPUT_SHAPE, device=device, dtype=dtype)

    # -------------- 1. warm-up --------------
    with torch.no_grad():
        for _ in range(NUM_WARMUP):
            _ = model(dummy)
    torch.cuda.synchronize()
    import time
    # -------------- 2. 纯模型推理测速 --------------
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(NUM_TEST):
            _ = model(dummy)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    pure_latency = (t1 - t0) / NUM_TEST * 1000  # ms
    pure_fps = NUM_TEST / (t1 - t0)

    print(f'[Pure model]  latency = {pure_latency:.3f} ms,  FPS = {pure_fps:.2f}')

    # -------------- 3. 端到端测速（含后处理） --------------
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(NUM_TEST):
            out = model(dummy)
            # 强制同步 CPU 端峰值检测，模拟真实阻塞
            centers = out['coarse_centers']  # 已经在 CPU
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    e2e_latency = (t1 - t0) / NUM_TEST * 1000  # ms
    e2e_fps = NUM_TEST / (t1 - t0)

    print(f'[End-to-end]  latency = {e2e_latency:.3f} ms,  FPS = {e2e_fps:.2f}')
