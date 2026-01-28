"""Chamfer Distance 测试"""
import torch
from metrics import ChamferDistance


def test_chamfer_distance():
    """测试 Chamfer Distance 计算"""
    cd = ChamferDistance(device='cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建测试点云
    pc1 = torch.randn(1000, 3)
    pc2 = torch.randn(1000, 3)
    
    # 计算距离
    dist = cd.compute(pc1, pc2)
    print(f"Chamfer Distance: {dist.item():.6f}")
    
    # 相同点云距离应接近0
    dist_same = cd.compute(pc1, pc1)
    print(f"Same point cloud distance: {dist_same.item():.6f}")
    assert dist_same.item() < 1e-5, "Same point cloud should have ~0 distance"


def test_chamfer_from_mesh():
    """测试从 mesh 文件计算 Chamfer Distance"""
    cd = ChamferDistance()
    
    # 使用测试数据
    dist = cd.compute_from_mesh(
        'pc_data/TE119946-GD01.obj',
        'pc_data/TE119947-GD01.obj',
        npoints=10000
    )
    print(f"CD from mesh: {dist.item():.6f}")


if __name__ == "__main__":
    test_chamfer_distance()
    test_chamfer_from_mesh()
