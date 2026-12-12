import os
import random
import shutil
from pathlib import Path

# ---------------------- 配置区域 ----------------------
raw_dir = Path(r"F:\BaiduNetdiskDownload\CCTSDB 2021")  # 你截图中的原始数据集路径
target_dir = Path(r"F:\CCTSDB2021_YOLO")  # 整理后的输出路径
val_ratio = 0.1  # 验证集比例，0.1 代表 10% (即 8:1:1 划分)

# 类别映射 (根据 dataset 说明，0/1/2 对应如下)
class_names = {
    0: "mandatory",
    1: "prohibitory",
    2: "warning"
}


# ----------------------------------------------------

def make_dirs(base_path):
    """创建 YOLO 训练所需的目录结构"""
    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            (base_path / "images" / split).mkdir(parents=True, exist_ok=True)
            (base_path / "labels" / split).mkdir(parents=True, exist_ok=True)


def copy_files(img_list, label_dir, split_name):
    """复制图像和对应的标签文件到目标目录"""
    for img_path in img_list:
        # 复制图像
        shutil.copy(img_path, target_dir / "images" / split_name / img_path.name)
        # 复制标签（同名 .txt 文件）
        label_path = label_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy(label_path, target_dir / "labels" / split_name / label_path.name)


def create_yaml(target_dir, class_names):
    """生成 YOLO 训练用的 yaml 配置文件"""
    yaml_content = f"""path: {target_dir.as_posix()}
train: images/train
val: images/val
test: images/test

names:
"""
    for idx, name in class_names.items():
        yaml_content += f"  {idx}: {name}\n"

    with open(target_dir / "cctsdb2021.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"✅ YAML 文件已生成: {target_dir / 'cctsdb2021.yaml'}")


def main():
    print("🚀 开始整理 CCTSDB 2021 数据集...")
    make_dirs(target_dir)


    # 1. 处理官方测试集 (保持不变)
    print("📦 正在复制官方测试集...")
    test_img_dir = raw_dir / "test_img"
    test_label_dir = raw_dir / "test_labels"
    test_imgs = list(test_img_dir.glob("*.jpg")) + list(test_img_dir.glob("*.png"))
    copy_files(test_imgs, test_label_dir, "test")
    print(f"   - 测试集: {len(test_imgs)} 张图像")

    # 2. 从官方训练集中划分 训练集 & 验证集
    print("📦 正在划分官方训练集为 训练集 / 验证集...")
    all_train_imgs = list((raw_dir / "train_img").glob("*.jpg")) + list((raw_dir / "train_img").glob("*.png"))
    random.seed(42)  # 固定随机种子，保证可复现
    random.shuffle(all_train_imgs)

    split_idx = int(len(all_train_imgs) * (1 - val_ratio))
    train_imgs = all_train_imgs[:split_idx]
    val_imgs = all_train_imgs[split_idx:]

    copy_files(train_imgs, raw_dir / "train_labels", "train")
    copy_files(val_imgs, raw_dir / "train_labels", "val")
    print(f"   - 训练集: {len(train_imgs)} 张图像")
    print(f"   - 验证集: {len(val_imgs)} 张图像")

    # 3. 生成 YAML
    create_yaml(target_dir, class_names)
    print("\n🎉 全部完成！数据集已就绪，可以开始训练。")


if __name__ == "__main__":
    main()