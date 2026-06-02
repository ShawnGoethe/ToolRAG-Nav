"""
主运行脚本: 运行ToolRAG-Nav Agent在VLN-CE基准上
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.tool_rag_agent import ToolRAGNavAgent
from environment.vlnce_env import VLNCEEnvironment
from evaluation.evaluator import VLNEvaluator, EpisodeResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run ToolRAG-Nav Agent")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="Path to config file")
    parser.add_argument("--split", type=str, default="val_unseen",
                       choices=["val_seen", "val_unseen", "train"],
                       help="Evaluation split")
    parser.add_argument("--max_episodes", type=int, default=None,
                       help="Max number of episodes to evaluate")
    parser.add_argument("--save_trajectory", action="store_true",
                       help="Save navigation trajectories")
    parser.add_argument("--output_dir", type=str, default="results/",
                       help="Output directory")
    return parser.parse_args()


def run_evaluation(config, split="val_unseen", max_episodes=None, 
                   save_trajectory=False, output_dir="results/"):
    """运行完整评估"""
    
    # 初始化环境
    env = VLNCEEnvironment(config.env)
    env.setup()
    
    # 初始化Agent
    agent = ToolRAGNavAgent(config)
    
    # 初始化评估器
    evaluator = VLNEvaluator(success_distance=3.0)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取数据集的episode列表
    episodes = get_episode_list(env, split, max_episodes)
    logger.info(f"Running evaluation on {len(episodes)} episodes ({split})")
    
    all_trajectories = []
    
    for i, episode_info in enumerate(episodes):
        logger.info(f"Episode {i+1}/{len(episodes)}: {episode_info.get('episode_id', i)}")
        
        # 重置环境
        obs = env.reset(episode_idx=episode_info.get("index", i))
        instruction = episode_info.get("instruction", "")
        
        if not instruction and hasattr(env.current_episode, 'instruction'):
            instruction = env.current_episode.instruction
            if hasattr(instruction, 'instruction_text'):
                instruction = instruction.instruction_text
        
        # 运行Agent
        start_time = time.time()
        state = agent.navigate(env, instruction)
        elapsed = time.time() - start_time
        
        # 获取最终状态
        final_pos = env.get_agent_state()["position"]
        target_pos = get_target_position(env)
        path_positions = [t.get("position", np.zeros(3)) for t in state.trajectory]
        shortest_path = get_shortest_path_length(env)
        
        # 评估
        metadata = {
            "reflections": state.reflection_count,
            "tool_calls": sum(1 for t in state.trajectory if t.get("tool_results")),
            "retrieval_count": sum(1 for t in state.trajectory if t.get("retrieved")),
        }
        
        result = evaluator.evaluate_episode(
            final_position=np.array(final_pos),
            target_position=np.array(target_pos),
            path_positions=path_positions if path_positions else [np.zeros(3)],
            shortest_path_length=shortest_path,
            episode_id=episode_info.get("episode_id", str(i)),
            instruction=instruction,
            metadata=metadata,
        )
        
        logger.info(
            f"  Result: SR={result.success}, NE={result.navigation_error:.2f}m, "
            f"SPL={result.spl:.3f}, Steps={result.steps}, Time={elapsed:.1f}s"
        )
        
        # 保存轨迹
        if save_trajectory:
            traj_data = {
                "episode_id": episode_info.get("episode_id", str(i)),
                "instruction": instruction,
                "trajectory": state.trajectory,
                "result": {
                    "success": result.success,
                    "spl": result.spl,
                    "ne": result.navigation_error,
                    "steps": result.steps,
                },
            }
            all_trajectories.append(traj_data)
    
    # 打印结果
    metrics = evaluator.compute_metrics()
    evaluator.print_metrics(metrics)
    
    # 保存结果
    result_path = os.path.join(output_dir, f"results_{split}.json")
    evaluator.save_results(result_path)
    
    if save_trajectory and all_trajectories:
        traj_path = os.path.join(output_dir, f"trajectories_{split}.json")
        with open(traj_path, "w") as f:
            json.dump(all_trajectories, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Trajectories saved to {traj_path}")
    
    # 按路径长度分析
    length_metrics = evaluator.compute_metrics_by_path_length()
    logger.info("\nResults by path length:")
    for bin_name, bin_metrics in length_metrics.items():
        logger.info(f"  {bin_name}: n={bin_metrics['count']}, "
                    f"SR={bin_metrics['sr']:.1%}, SPL={bin_metrics['spl']:.3f}")
    
    # 检索统计
    retrieval_stats = agent.retriever.get_stats()
    logger.info(f"\nRetrieval stats: {json.dumps(retrieval_stats, indent=2)}")
    
    # 工具使用统计
    tool_info = agent.tool_registry.get_tool_info()
    logger.info(f"\nTool availability: {json.dumps(tool_info, indent=2, default=str)}")
    
    env.close()
    return metrics


def get_episode_list(env, split, max_episodes=None):
    """获取episode列表"""
    episodes = []
    # 简化实现: 使用环境内部的episode列表
    if hasattr(env, 'env') and hasattr(env.env, 'episodes'):
        all_episodes = env.env.episodes
        for idx, ep in enumerate(all_episodes):
            episodes.append({
                "index": idx,
                "episode_id": str(idx),
                "instruction": str(getattr(ep, 'instruction', '')),
            })
    else:
        # Mock模式
        for i in range(min(max_episodes or 10, 10)):
            episodes.append({
                "index": i,
                "episode_id": str(i),
                "instruction": f"Walk to the kitchen and stop near the refrigerator. (mock #{i})",
            })
    
    if max_episodes:
        episodes = episodes[:max_episodes]
    
    return episodes


def get_target_position(env):
    """获取目标位置"""
    if hasattr(env, 'current_episode') and env.current_episode is not None:
        if hasattr(env.current_episode, 'goals'):
            goals = env.current_episode.goals
            if goals:
                return np.array(goals[0].position) if hasattr(goals[0], 'position') else np.zeros(3)
    return np.zeros(3)


def get_shortest_path_length(env):
    """获取最短路径长度"""
    if hasattr(env, 'current_episode') and env.current_episode is not None:
        if hasattr(env.current_episode, 'info'):
            return env.current_episode.info.get('geodesic_distance', 5.0)
    return 5.0


if __name__ == "__main__":
    args = parse_args()
    
    # 加载配置
    config = OmegaConf.load(args.config)
    
    # 运行评估
    metrics = run_evaluation(
        config=config,
        split=args.split,
        max_episodes=args.max_episodes,
        save_trajectory=args.save_trajectory,
        output_dir=args.output_dir,
    )
