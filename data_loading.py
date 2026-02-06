import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import random
import json
from tool import show_batch

class VibrationCircleDataset(Dataset):
    def __init__(self, data_root: str, phase: str = "train",
                 strong_aug: bool = True, fixed_seed: int = 42, scale=0.5,
                 ):
        """
        phase: "train" 或 "val"
        strong_aug: 只在训练集开启强增强
        fixed_seed: 保证每次 __getitem__ 的随机性完全一致
        """
        self.data_root = Path(data_root)
        self.phase = phase
        self.strong_aug = strong_aug and (phase == "train")
        self.scale = scale


        # 固定所有随机种子（关键！）
        self.rng = random.Random(fixed_seed)
        self.np_rng = np.random.RandomState(fixed_seed)
        torch.manual_seed(fixed_seed)

        # 获取所有图像目录（修复：检查目录中是否有必要的文件）
        self.image_dirs = []
        for p in self.data_root.iterdir():
            if p.is_dir():
                # 检查目录中是否有必要的文件
                bmp_files = list(p.glob("*.bmp"))
                if (p / "heatmap.npy").exists() and bmp_files:
                    self.image_dirs.append(p)

        # 按目录名排序（关键！保证时间顺序）
        self.image_dirs = sorted(self.image_dirs, key=lambda x: x.name)

        # 取最后 1000 张（如果不足1000则取全部）
        self.image_dirs_for_train = self.image_dirs[-1000:] if len(self.image_dirs) > 1000 else self.image_dirs
        self.image_dirs_for_test = self.image_dirs[:1000] if len(self.image_dirs) > 1000 else self.image_dirs

        # 7:3 划分
        split_idx = int(len(self.image_dirs_for_train) * 0.7)
        if phase == "train":
            self.image_dirs = self.image_dirs_for_train[:split_idx]
        elif phase == "val":
            self.image_dirs = self.image_dirs_for_train[split_idx:]
        elif phase == "test":
            self.image_dirs = self.image_dirs[:1000]

        print(f"[{phase.upper()}] Loaded {len(self.image_dirs)} images")

    def __len__(self):
        # 返回有效长度（减去边界，确保每个样本都有完整的前后帧）
        return len(self.image_dirs)

    def _get_image_path(self, folder: Path) -> Path:
        """获取图像文件路径（处理可能的多个bmp文件）"""
        bmp_files = list(folder.glob("*.bmp"))
        if not bmp_files:
            raise FileNotFoundError(f"No BMP file found in {folder}")
        # 如果有多个bmp文件，选择第一个（通常应该只有一个）
        return bmp_files[0]

    def _load_circle_coordinates(self, folder: Path) -> torch.Tensor:
        """
        从circles_info.json加载圆心坐标
        返回: (6, 2) 的tensor, 每个圆心的(x, y)坐标
        顺序: [左上, 左中, 左下, 右上, 右中, 右下]
        """
        json_path = folder / "circles_info.json"
        if not json_path.exists():
            raise FileNotFoundError(f"circles_info.json not found in {folder}")

        with open(json_path, 'r', encoding='utf-8') as f:
            circles_data = json.load(f)

        # 按照通道顺序提取坐标: 0,1,2,3,4,5
        coords = []
        for circle_idx in range(6):
            circle_key = str(circle_idx)
            if circle_key in circles_data:
                circle_info = circles_data[circle_key]
                if circle_info["center_x"] is not None and circle_info["center_y"] is not None:
                    coords.append([circle_info["center_x"], circle_info["center_y"]])
                else:
                    coords.append([-1.0, -1.0])  # 无效坐标标记
            else:
                coords.append([-1.0, -1.0])  # 无效坐标标记

        return torch.tensor(coords, dtype=torch.float32)  # (6, 2)

    def _load_single_frame(self, idx: int):
        """加载单帧数据（图像、热图、坐标）"""
        folder = self.image_dirs[idx]

        # 加载图像
        img_path = self._get_image_path(folder)
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_LINEAR)

        # 加载热图
        heatmap = np.load(folder / "heatmap.npy").astype(np.float32)  # (6, H, W)
        heatmap = torch.from_numpy(heatmap).unsqueeze(0)  # (1,6,H,W)
        _, _, h, w = heatmap.shape
        heatmap = torch.nn.functional.interpolate(
            heatmap, size=(int(h * self.scale), int(w * self.scale)), mode='bilinear', align_corners=False)
        heatmap = heatmap.squeeze(0).numpy()  # (6, H, W)

        # 加载坐标
        coords = self._load_circle_coordinates(folder)
        coords = coords * self.scale

        return img, heatmap, coords, folder.name

    def _generate_augment_params(self):
        """
        生成一组增强参数，用于应用到所有3帧上，保证时序一致性
        返回: dict 包含所有增强参数
        """
        params = {}

        # 1. 亮度/对比度/伽马参数
        params['do_color_aug'] = self.rng.random() < 0.5
        if params['do_color_aug']:
            params['alpha'] = self.rng.uniform(0.9, 1.1)  # 对比度
            params['beta'] = self.rng.uniform(-10, 10)  # 亮度
            params['gamma'] = self.rng.uniform(0.9, 1.1)  # 伽马

        # 2. 高斯模糊参数
        params['do_blur'] = self.rng.random() < 0.5
        if params['do_blur']:
            params['ksize'] = self.rng.choice([3, 5])
            params['sigma'] = self.rng.uniform(0.4, 0.5)

        # 3. 旋转和缩放参数
        params['do_affine'] = self.rng.random() < 0.5
        if params['do_affine']:
            params['angle'] = self.rng.uniform(-4, 4)
            params['scale'] = self.rng.uniform(0.96, 1.04)

        # 4. 高斯噪声参数
        params['do_noise'] = self.rng.random() < 0.5
        if params['do_noise']:
            params['noise_std'] = self.rng.uniform(1, 3)

        return params

    def _apply_augment(self, img, heatmap, coords, params):
        """
        使用给定的参数对单帧进行增强
        """
        h, w = img.shape[:2]

        # 1. 随机亮度/对比度/伽马（模拟不同曝光）
        if params.get('do_color_aug', False):
            alpha = params['alpha']
            beta = params['beta']
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

            gamma = params['gamma']
            look_up = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(256)]).astype("uint8")
            img = cv2.LUT(img, look_up)

        # 2. 高斯模糊（模拟轻微离焦）
        if params.get('do_blur', False):
            ksize = params['ksize']
            sigma = params['sigma']
            img = cv2.GaussianBlur(img, (ksize, ksize), sigma)

        # 3. 轻微旋转 ±4° + 缩放 0.95~1.05（保持圆形不变形）
        M = None
        if params.get('do_affine', False):
            angle = params['angle']
            scale = params['scale']
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, scale)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
            for c in range(6):
                heatmap[c] = cv2.warpAffine(heatmap[c], M, (w, h), flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            # 如果提供了坐标，也需要对坐标进行变换
            if coords is not None:
                # 将坐标转换为齐次坐标
                ones = torch.ones((coords.shape[0], 1))
                homogenous_coords = torch.cat([coords, ones], dim=1)  # (6, 3)

                # 应用变换矩阵
                M_tensor = torch.tensor(M, dtype=torch.float32)  # (2, 3)
                transformed_coords = torch.mm(homogenous_coords, M_tensor.t())  # (6, 2)
                coords = transformed_coords

        # 4. 添加轻微高斯噪声
        if params.get('do_noise', False):
            noise_std = params['noise_std']
            noise = self.np_rng.normal(0, noise_std, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img, heatmap, coords

    def __getitem__(self, idx):
        # 关键：使用固定种子，确保同一个 idx 永远返回同一增强结果
        seed = hash((self.phase, idx)) & 0xffffffff
        self.rng.seed(seed)
        self.np_rng.seed(seed)
        torch.manual_seed(seed)

        img, heatmap, coords, name = self._load_single_frame(idx)

        if self.strong_aug:
            # 生成一组增强参数（基于当前样本的seed）
            aug_params = self._generate_augment_params()
            img, heatmap, coords = self._apply_augment(img, heatmap, coords, aug_params)

        # 3. 返回单帧格式
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # (3, H, W)
        heatmap = torch.from_numpy(heatmap)  # (6, H, W)
        # coords 已经是 (6, 2)

        result = {
            "image": img,  # (9, H, W)   - 3帧RGB堆叠
            "heatmap": heatmap,  # (18, H, W)  - 3帧×6个圆的热图堆叠
            "coordinates": coords,  # (3, 6, 2)   - 3帧×6个圆的坐标
        }

        return result



# ==================== 使用示例（完全可复现）===================
if __name__ == "__main__":
    # 测试数据集（启用坐标返回）
    train_dataset = VibrationCircleDataset(
        data_root="../../new_output", phase="train", strong_aug=True, fixed_seed=42)
    val_dataset = VibrationCircleDataset(
        data_root="../../new_output", phase="val", strong_aug=False, fixed_seed=42)

    # 检查数据集大小（注意：有效长度减少了2，因为需要前后帧）
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")

    if len(val_dataset) > 0:
        # 测试加载一个样本
        sample = val_dataset[0]
        print(f"\nStacked Image shape: {sample['image'].shape}")        # 应该是 (9, H, W)
        print(f"Stacked Heatmap shape: {sample['heatmap'].shape}")      # 应该是 (18, H, W)
        print(f"Stacked Coordinates shape: {sample['coordinates'].shape}")  # 应该是 (3, 6, 2)

        train_loader = DataLoader(
            train_dataset,
            batch_size=8,
            num_workers=0,
            pin_memory=True,
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=8,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )

        print(f"\nTrain batches per epoch: {len(train_loader)}")
        print(f"Val samples: {len(val_loader.dataset)}")

        # 测试可复现性
        for epoch in range(3):
            print(f"\n=== Epoch {epoch + 1} ===")
            for i, batch in enumerate(train_loader):
                if i == 0:
                    print(f"Batch 0 stacked image shape: {batch['image'].shape}")
                    print(f"Batch 0 stacked heatmap shape: {batch['heatmap'].shape}")
                    print(f"Batch 0 stacked coords shape: {batch['coordinates'].shape}")
                    print(f"Batch 0 image mean: {batch['image'][0].mean():.4f}")
                    print(f"Batch 0 heatmap mean: {batch['heatmap'][0].mean():.4f}")
                    show_batch(batch, epoch=epoch + 1)
                if i >= 2:
                    break
    else:
        print("训练数据集为空，请检查数据路径和文件结构")