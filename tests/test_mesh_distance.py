"""Mesh Distance 测试"""
from metrics import MeshDistance


def test_mesh_distance():
    """测试 Mesh Distance 计算"""
    md = MeshDistance()
    
    # 计算两个不同 mesh 之间的距离
    dist = md.compute_from_mesh(
        'pc_data/TE119946-GD01.obj',
        'pc_data/TE119947-GD01.obj'
    )
    print(f"Mesh Distance (different): {dist.item():.6f}")
    
    # 相同 mesh 距离应接近 0
    dist_same = md.compute_from_mesh(
        'pc_data/TE119946-GD01.obj',
        'pc_data/TE119946-GD01.obj'
    )
    print(f"Mesh Distance (same): {dist_same.item():.6f}")


if __name__ == "__main__":
    test_mesh_distance()
