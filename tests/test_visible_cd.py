"""Visible Surface CD 测试"""
from metrics import VisibleSurfaceCD

def test_visible_surface_cd():
    """测试 VisibleSurfaceCD 计算"""

    # 初始化
    vcd = VisibleSurfaceCD(num_views=10) # 测试用减少视角
    
    # 这里我们没有真实的测试 mesh，仅检查初始化
    # print("VisibleSurfaceCD initialized successfully")
    
    # 如果有测试文件可以取消注释
    result = vcd.compute_from_mesh('pc_data/TE119946-GD01.obj', 'pc_data/TE119947-GD01.obj', npoints=10000)
    print(result)
    print(f"Self-CD: {result['CD']}")
    assert result['CD'] < 1e-5


if __name__ == "__main__":
    test_visible_surface_cd()
