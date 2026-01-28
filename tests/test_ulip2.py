"""ULIP2 Metric 测试"""
from metrics import ULIP2Metric
from metrics.common import create_dataloader

def test_ulip2_encode_mesh():
    """测试 ULIP2 mesh 编码"""
    metric = ULIP2Metric(model_type='10k')
    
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


def test_ulip2_evaluate_dataset():
    """测试 ULIP2 数据集评估"""
    metric = ULIP2Metric(model_type='10k')
    dataloader = create_dataloader(
        name='image_pair',
        data_path='/home/wangxinxing/code/evaluation/temp_data/data.txt',
        preprocess=metric.preprocess,
        batch_size=2,
        num_workers=1,
    )
    result = metric.evaluate_dataset(dataloader, return_details=True)
    print(result)


def test_model_model_pair_ulip2():
    """测试模型-模型配对 ULIP2"""
    data_path = '/cache/wangxinxing/data/eval_dataset/modelmodel/model_model_pairs.txt'
    dataloader = create_dataloader(
        data_path=data_path,
        name='model_pair',
        batch_size=2,
        num_workers=1,
    )
    ulip2 = ULIP2Metric(model_type='10k')
    result = ulip2.evaluate_model_model_pair(dataloader, return_details=True)
    print(result)


if __name__ == "__main__":
    test_model_model_pair_ulip2()
