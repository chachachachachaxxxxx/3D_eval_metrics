"""数据集测试"""
import os
import tempfile
import torch
from metrics.common import ModelImagePairDataset, ModelModelPairDataset, create_dataloader
from metrics.ulip2.metric import ULIP2Metric


def test_model_model_pair_ulip2():
    """测试模型-模型配对 ULIP2"""
    data_path = '/cache/wangxinxing/data/eval_dataset/modelmodel/model_model_pairs.txt'
    dataloader = create_dataloader(
        name='model_pair',
        batch_size=2,
        num_workers=1,
        data_path=data_path,
        npoints=10000,
        use_color=False
    )
    ulip2 = ULIP2Metric()
    result = ulip2.evaluate_model_model_pair(dataloader, return_details=True)
    print(result)

if __name__ == "__main__":
    test_model_model_pair_ulip2()