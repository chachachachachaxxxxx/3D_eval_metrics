"""Uni3D Metric 测试"""
from metrics import Uni3DMetric


def test_uni3d_encode_mesh():
    """测试 Uni3D mesh 编码"""
    metric = Uni3DMetric.from_pretrained('uni3d-g')
    
    mesh_list = [
        'temp_data/815-XP001108-GD01.obj',
        'temp_data/hunyuan.glb',
        'temp_data/815-XP001108-GD01_0016_rgb_lora.glb'
    ]
    
    # 编码 mesh 列表
    embeddings = metric.encode_mesh(mesh_list)
    
    # 计算相似度
    print(f"Similarity (0 vs 1): {(embeddings[0] @ embeddings[1]).item():.4f}")
    print(f"Similarity (0 vs 2): {(embeddings[0] @ embeddings[2]).item():.4f}")




if __name__ == "__main__":
    test_uni3d_encode_mesh()
