import pandas as pd
from model import TwoStageMultiScaleResidualModel
from tqdm import tqdm
import numpy as np
import torch
from data_loading import VibrationCircleDataset
from torch.utils.data import DataLoader
import cv2
import os
# ==================== 配置区域 ====================
root_folder = r"../../new_output"  # 根文件夹路径
output_excel = "tag_centers.xlsx"  # 输出Excel文件名
batch_size = 8  # 批量处理大小
weight_path= 'checkpoints/best_refine_model.pth'
# =================================================

def load_model(weights, device):
    """加载预训练模型"""
    model = TwoStageMultiScaleResidualModel(num_classes=6,crop_size=8)
    ckpt = torch.load(weights, map_location=device)
    model.load_state_dict(ckpt)
    model.eval().to(device)
    return model


def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    model = load_model(weight_path, device)

    # 创建测试数据集
    test_dataset = VibrationCircleDataset(
        data_root=root_folder,
        phase="test",  # 使用test模式
        strong_aug=False,  # 不启用数据增强
        fixed_seed=42)

    print(f"测试数据集大小: {len(test_dataset)}")

    # 创建测试数据加载器
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # 测试时不shuffle
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )

    all_rows_original = []  # 原始坐标
    all_rows_displacement = []  # 位移
    row_displacement_avg = []
    # 存储第一帧的坐标（作为参考帧）
    first_frame_coords = None

    # 开始预测
    model.eval()  # 设置为评估模式
    with torch.no_grad():  # 不计算梯度
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="预测中")):
            # 将数据移动到设备
            images = batch['image'].to(device)

            # 前向传播
            outputs = model(images)  # 输出形状: (batch_size, 4, H, W)
            centers = outputs['coarse_centers']
            centers = centers.detach().cpu().numpy()

            # 对于batch中的每个样本
            for i in range(images.shape[0]):
                # 获取原始样本信息
                folder_idx = batch_idx * batch_size + i
                if folder_idx >= len(test_dataset):
                    break

                folder = test_dataset.image_dirs[folder_idx]
                img_path = test_dataset._get_image_path(folder)
                img_name = img_path.name

                # 当前帧的坐标
                current_coords = centers[i]  # shape: (4, 2)

                # 如果是第一帧，保存作为参考
                if folder_idx == 0:
                    first_frame_coords = current_coords.copy()

                # 第一个表单：原始坐标
                row_original = {
                    "图像名称": img_name,
                    "dx_0": current_coords[0][0],
                    "dx_1": current_coords[1][0],
                    "dx_2": current_coords[2][0],
                    "dx_3": current_coords[3][0],
                    "dx_4": current_coords[4][0],
                    "dx_5": current_coords[5][0],
                }
                all_rows_original.append(row_original)

                # 第二个表单：计算位移
                row_displacement = {
                    "image": img_name,
                }


                if first_frame_coords is not None:
                    # 计算四个点相对于第一帧的位移
                    for point_idx in range(6):
                        # 位移 = 当前坐标 - 第一帧坐标
                        if (not np.isnan(current_coords[point_idx][0]) and
                                not np.isnan(first_frame_coords[point_idx][0])):
                            dx = current_coords[point_idx][0] - first_frame_coords[point_idx][0]
                            row_displacement[f"dx_{point_idx}"] = dx
                        else:
                            row_displacement[f"dx_{point_idx}"] = np.nan
                else:
                    # 还没有第一帧坐标，暂时设为NaN
                    for point_idx in range(6):
                        row_displacement[f"dx_{point_idx}"] = np.nan

                all_rows_displacement.append(row_displacement)

                # 第三个表单：每层位移
                row_displacement_avg.append({'layer1_mean': (row_displacement['dx_0'] + row_displacement['dx_3']) / 2.0,
                                        'layer2_mean': (row_displacement['dx_1'] + row_displacement['dx_4']) / 2.0,
                                        'layer3_mean': (row_displacement['dx_2'] + row_displacement['dx_5']) / 2.0})

    # 保存到Excel，创建两个工作表
    if all_rows_original:
        # 创建DataFrame
        df_original = pd.DataFrame(all_rows_original)
        df_displacement = pd.DataFrame(all_rows_displacement)
        de_displacement_avg = pd.DataFrame(row_displacement_avg)
        # 使用ExcelWriter创建多个工作表
        with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
            df_original.to_excel(writer, sheet_name='true_coords', index=False)
            df_displacement.to_excel(writer, sheet_name='6col_shift', index=False)
            de_displacement_avg.to_excel(writer, sheet_name='3layer_avg', index=False)

        print(f"\n完成！数据已保存到 {output_excel}")
        print(f"原始坐标表: {len(all_rows_original)} 行")
        print(f"位移表: {len(all_rows_displacement)} 行")

        print("\n原始坐标表预览:")
        print(df_original.head())
        print("\n位移表预览:")
        print(df_displacement.head())

    else:
        print("没有找到任何数据，请检查数据路径")


if __name__ == "__main__":
    main()