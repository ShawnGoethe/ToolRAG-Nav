"""
基准测试脚本: 在R2R-CE和RxR-CE上运行完整评估
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.run_agent import run_evaluation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_full_benchmark(config_path, output_dir, max_episodes=None, save_trajectory=True):
    """运行完整基准测试"""
    
    config = OmegaConf.load(config_path)
    
    datasets = ["r2r_ce", "rxr_ce"]
    splits = ["val_seen", "val_unseen"]
    
    all_results = {}
    
    for dataset in datasets:
        for split in splits:
            logger.info(f"\n{'='*60}")
            logger.info(f"Benchmark: {dataset} / {split}")
            logger.info(f"{'='*60}")
            
            # 更新配置
            config.env.dataset = dataset
            
            # 运行评估
            dataset_output_dir = os.path.join(output_dir, f"{dataset}_{split}")
            
            try:
                metrics = run_evaluation(
                    config=config,
                    split=split,
                    max_episodes=max_episodes,
                    save_trajectory=save_trajectory,
                    output_dir=dataset_output_dir,
                )
                all_results[f"{dataset}/{split}"] = metrics
            except Exception as e:
                logger.error(f"Benchmark failed for {dataset}/{split}: {e}")
                all_results[f"{dataset}/{split}"] = {"error": str(e)}
    
    # 保存汇总结果
    summary_path = os.path.join(output_dir, "benchmark_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    
    # 打印汇总表
    print("\n" + "=" * 80)
    print("Benchmark Summary")
    print("=" * 80)
    print(f"{'Dataset/Split':<25} {'SR':>8} {'SPL':>8} {'NE':>8} {'OSR':>8} {'Steps':>8}")
    print("-" * 80)
    for key, m in all_results.items():
        if "error" not in m:
            print(f"{key:<25} {m.get('success_rate',0):>7.1%} {m.get('spl',0):>7.3f} "
                  f"{m.get('navigation_error',0):>7.2f} {m.get('oracle_success_rate',0):>7.1%} "
                  f"{m.get('avg_steps',0):>7.1f}")
    print("=" * 80)
    
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ToolRAG-Nav Full Benchmark")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output_dir", type=str, default="results/benchmark/")
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--no_trajectory", action="store_true")
    args = parser.parse_args()
    
    run_full_benchmark(
        config_path=args.config,
        output_dir=args.output_dir,
        max_episodes=args.max_episodes,
        save_trajectory=not args.no_trajectory,
    )
