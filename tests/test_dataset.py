"""数据集测试"""
import os
import tempfile
import torch
from metrics.common import ModelImagePairDataset, ModelModelPairDataset, create_dataloader


def test_model_image_pair_dataset():
    """测试 ModelImagePairDataset"""
    data_path = 'temp_data/data.txt'
    # 创建数据集
    dataset = ModelImagePairDataset(
        data_path=data_path,
        npoints=1000,
        use_color=False,
        preprocess=None
    )

    # 检查数据集长度
    assert len(dataset) == 2, f"Expected 2 samples, got {len(dataset)}"

    # 获取第一个样本
    pc, image, model_rel, image_rel = dataset[0]

    # 验证返回的数据类型和形状
    assert isinstance(pc, torch.Tensor), "Point cloud should be torch.Tensor"
    assert pc.shape[1] == 3, "Point cloud should have 3D coordinates"
    assert pc.shape[0] == 1000, "Point cloud should have 1000 points"

    # 验证图像
    from PIL import Image
    assert isinstance(image, Image.Image), "Image should be PIL.Image"

    # 验证路径
    assert model_rel == "models/chair.obj", f"Expected 'models/chair.obj', got {model_rel}"
    assert image_rel == "images/chair.png", f"Expected 'images/chair.png', got {image_rel}"

    print("✓ ModelImagePairDataset test passed")



def test_model_model_pair_dataset():
    """测试 ModelModelPairDataset"""
    # 创建临时数据文件
    # 创建数据集
    data_path = 'temp_data/data.txt'
    dataset = ModelModelPairDataset(
        data_path=data_path,
        npoints=1000,
        use_color=False
    )

    # 检查数据集长度
    assert len(dataset) == 2, f"Expected 2 samples, got {len(dataset)}"

    # 获取第一个样本
    pc1, pc2, model1_rel, model2_rel = dataset[0]

    # 验证返回的数据类型和形状
    assert isinstance(pc1, torch.Tensor), "First point cloud should be torch.Tensor"
    assert isinstance(pc2, torch.Tensor), "Second point cloud should be torch.Tensor"
    assert pc1.shape[1] == 3, "First point cloud should have 3D coordinates"
    assert pc2.shape[1] == 3, "Second point cloud should have 3D coordinates"
    assert pc1.shape[0] == 1000, "First point cloud should have 1000 points"
    assert pc2.shape[0] == 1000, "Second point cloud should have 1000 points"

    # 验证路径
    assert model1_rel == "models/chair.obj", f"Expected 'models/chair.obj', got {model1_rel}"
    assert model2_rel == "models/chair_gt.obj", f"Expected 'models/chair_gt.obj', got {model2_rel}"

    print("✓ ModelModelPairDataset test passed")



def test_create_dataloader():
    """测试 create_dataloader 工厂函数"""
    # 创建临时数据文件
    data_path = 'temp_data/data.txt'
    # 测试 image_pair 数据集
    dataloader = create_dataloader(
        name='image_pair',
        data_path=data_path,
        preprocess=None,
        batch_size=1,
        npoints=100,
        use_color=False
    )

    assert dataloader.batch_size == 1, "Batch size should be 1"
    assert len(dataloader.dataset) == 1, "Dataset should have 1 sample"

    # 测试 model_pair 数据集
    dataloader = create_dataloader(
        name='model_pair',
        data_path=data_path,
        batch_size=1,
        npoints=100,
        use_color=False
    )

    assert dataloader.batch_size == 1, "Batch size should be 1"
    assert len(dataloader.dataset) == 1, "Dataset should have 1 sample"

    print("✓ create_dataloader test passed")


if __name__ == "__main__":
    test_model_image_pair_dataset()
    test_model_model_pair_dataset()
    test_create_dataloader()
    print("All dataset tests passed!")