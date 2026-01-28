
import os
import torch
import json
from metrics import create_metric, Uni3DMetric
from metrics.common import create_dataloader

def test_calculate_similarity():
    """
    计算三个模型对数据集的相似度
    """
    
    # 1. 配置
    data_dir = "/cache/wangxinxing/data/eval_dataset/modelmodel/"
    datasets = {
        "hunyuan": os.path.join(data_dir, "model_pairs_hunyuan.txt"),
        "step1x": os.path.join(data_dir, "model_pairs_step1x.txt"),
        "trellis2": os.path.join(data_dir, "model_pairs_trellis2.txt")
    }
    
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 2. 初始化指标
    # 使用 Uni3D (Giant) 和 ULIP2 (10k)
    metrics = {}
    
    try:
        print("Initializing Uni3D-giant...")
        metrics["uni3d"] = Uni3DMetric.from_pretrained('uni3d-g', device=device)
    except Exception as e:
        print(f"Failed to load Uni3D: {e}")

    try:
        print("Initializing ULIP2-10k...")
        metrics["ulip2"] = create_metric('ulip2', model_type='10k', device=device)
    except Exception as e:
        print(f"Failed to load ULIP2: {e}")
        
    if not metrics:
        print("No metrics loaded. Exiting.")
        return

    # 3. 评估循环
    for dataset_name, data_path in datasets.items():
        print(f"\n{'='*20} Evaluating {dataset_name} {'='*20}")
        if not os.path.exists(data_path):
            print(f"Warning: Dataset file not found: {data_path}. Skipping.")
            continue
            
        print(f"Data path: {data_path}")
        
        # 为每个指标运行评估
        for metric_name, metric in metrics.items():
            print(f"Running {metric_name}...")
            
            # 创建 DataLoader
            dataloader = create_dataloader(
                name='model_pair',
                data_path=data_path,
                batch_size=8,
                num_workers=4,
                npoints=metric.npoints,
                use_color=metric.use_color
            )
            
            # 计算相似度
            try:
                result = metric.evaluate_model_model_pair(dataloader, return_details=True)
                mean_sim = result['mean_similarity']
                print(f"[{metric_name}] Mean Similarity: {mean_sim:.4f}")
                
                # 保存结果
                output_file = os.path.join(results_dir, f"{dataset_name}_{metric_name}.json")
                with open(output_file, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f"Saved details to {output_file}")
                
            except Exception as e:
                print(f"Error evaluating {dataset_name} with {metric_name}: {e}")

if __name__ == "__main__":
    test_calculate_similarity()
