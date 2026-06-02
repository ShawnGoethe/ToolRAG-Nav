"""
VLN评估器: 计算SR, SPL, NE, OSR等指标
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EpisodeResult:
    """单个episode的评估结果"""
    episode_id: str
    instruction: str
    success: bool = False
    oracle_success: bool = False
    spl: float = 0.0
    navigation_error: float = 0.0
    path_length: float = 0.0
    shortest_path_length: float = 0.0
    steps: int = 0
    reflections: int = 0
    tool_calls: int = 0
    retrieval_count: int = 0


class VLNEvaluator:
    """
    VLN评估器
    
    标准指标:
    - SR (Success Rate): 成功率
    - SPL (Success weighted by Path Length): 路径长度加权成功率
    - NE (Navigation Error): 导航误差(米)
    - OSR (Oracle Success Rate): Oracle成功率(最近点)
    """
    
    def __init__(self, success_distance: float = 3.0):
        self.success_distance = success_distance
        self.results: List[EpisodeResult] = []
    
    def add_result(self, result: EpisodeResult):
        """添加一个episode的评估结果"""
        self.results.append(result)
    
    def evaluate_episode(self, 
                         final_position: np.ndarray,
                         target_position: np.ndarray,
                         path_positions: List[np.ndarray],
                         shortest_path_length: float,
                         episode_id: str = "",
                         instruction: str = "",
                         metadata: Dict = None) -> EpisodeResult:
        """
        评估单个episode
        
        Args:
            final_position: Agent最终位置
            target_position: 目标位置
            path_positions: Agent走过的所有位置
            shortest_path_length: 最短路径长度
            episode_id: Episode ID
            instruction: 导航指令
            metadata: 额外信息
        
        Returns:
            EpisodeResult
        """
        # 导航误差
        ne = float(np.linalg.norm(final_position - target_position))
        
        # 成功
        success = ne <= self.success_distance
        
        # Oracle成功 (路径上最近点)
        if path_positions:
            distances = [np.linalg.norm(np.array(p) - target_position) for p in path_positions]
            oracle_ne = float(min(distances))
            oracle_success = oracle_ne <= self.success_distance
        else:
            oracle_success = success
        
        # 路径长度
        path_length = 0.0
        for i in range(1, len(path_positions)):
            path_length += float(np.linalg.norm(
                np.array(path_positions[i]) - np.array(path_positions[i-1])
            ))
        
        # SPL
        if success and path_length > 0:
            spl = shortest_path_length / max(path_length, shortest_path_length)
        else:
            spl = 0.0
        
        result = EpisodeResult(
            episode_id=episode_id,
            instruction=instruction,
            success=success,
            oracle_success=oracle_success,
            spl=spl,
            navigation_error=ne,
            path_length=path_length,
            shortest_path_length=shortest_path_length,
            steps=len(path_positions),
        )
        
        if metadata:
            result.reflections = metadata.get("reflections", 0)
            result.tool_calls = metadata.get("tool_calls", 0)
            result.retrieval_count = metadata.get("retrieval_count", 0)
        
        self.results.append(result)
        return result
    
    def compute_metrics(self) -> Dict:
        """计算所有episode的聚合指标"""
        if not self.results:
            return {}
        
        n = len(self.results)
        metrics = {
            "total_episodes": n,
            "success_rate": sum(r.success for r in self.results) / n,
            "oracle_success_rate": sum(r.oracle_success for r in self.results) / n,
            "spl": sum(r.spl for r in self.results) / n,
            "navigation_error": sum(r.navigation_error for r in self.results) / n,
            "path_length": sum(r.path_length for r in self.results) / n,
            "avg_steps": sum(r.steps for r in self.results) / n,
            "avg_reflections": sum(r.reflections for r in self.results) / n,
            "avg_tool_calls": sum(r.tool_calls for r in self.results) / n,
        }
        
        return metrics
    
    def compute_metrics_by_path_length(self, bins: List[float] = [5, 10, 15, 20, 25, 30]) -> Dict:
        """按路径长度分桶计算指标"""
        results_by_bin = {f"<{b}m": [] for b in bins}
        results_by_bin[f">={bins[-1]}m"] = []
        
        for r in self.results:
            pl = r.shortest_path_length
            placed = False
            for b in bins:
                if pl < b:
                    results_by_bin[f"<{b}m"].append(r)
                    placed = True
                    break
            if not placed:
                results_by_bin[f">={bins[-1]}m"].append(r)
        
        metrics_by_bin = {}
        for bin_name, results in results_by_bin.items():
            if results:
                n = len(results)
                metrics_by_bin[bin_name] = {
                    "count": n,
                    "sr": sum(r.success for r in results) / n,
                    "spl": sum(r.spl for r in results) / n,
                    "ne": sum(r.navigation_error for r in results) / n,
                }
        
        return metrics_by_bin
    
    def print_metrics(self, metrics: Dict = None):
        """打印指标"""
        if metrics is None:
            metrics = self.compute_metrics()
        
        print("\n" + "=" * 50)
        print("VLN Evaluation Results")
        print("=" * 50)
        print(f"  Total Episodes:  {metrics.get('total_episodes', 0)}")
        print(f"  Success Rate:    {metrics.get('success_rate', 0):.1%}")
        print(f"  SPL:             {metrics.get('spl', 0):.1%}")
        print(f"  Nav Error:       {metrics.get('navigation_error', 0):.2f}m")
        print(f"  Oracle SR:       {metrics.get('oracle_success_rate', 0):.1%}")
        print(f"  Avg Path Length: {metrics.get('path_length', 0):.2f}m")
        print(f"  Avg Steps:       {metrics.get('avg_steps', 0):.1f}")
        print(f"  Avg Reflections: {metrics.get('avg_reflections', 0):.1f}")
        print(f"  Avg Tool Calls:  {metrics.get('avg_tool_calls', 0):.1f}")
        print("=" * 50)
    
    def save_results(self, save_path: str):
        """保存评估结果"""
        import json
        
        metrics = self.compute_metrics()
        episode_results = [
            {
                "episode_id": r.episode_id,
                "success": r.success,
                "spl": r.spl,
                "ne": r.navigation_error,
                "path_length": r.path_length,
                "steps": r.steps,
            }
            for r in self.results
        ]
        
        output = {
            "metrics": metrics,
            "episodes": episode_results,
        }
        
        with open(save_path, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {save_path}")
