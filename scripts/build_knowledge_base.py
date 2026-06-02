"""
构建知识库: 从VLN-CE训练集构建经验轨迹索引和场景先验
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

from knowledge.scene_priors import ScenePriorKnowledge, DEFAULT_SCENE_PRIORS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_experience_index(config):
    """
    从训练集构建经验轨迹的FAISS索引
    
    步骤:
    1. 运行基线Agent在训练集上收集成功轨迹
    2. 为每条轨迹生成CLIP嵌入
    3. 构建FAISS索引
    """
    import faiss
    from sentence_transformers import SentenceTransformer
    
    logger.info("Building experience trajectory index...")
    
    # 初始化编码器
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    dim = encoder.get_sentence_embedding_dimension()
    
    # 收集经验轨迹（这里需要你先运行基线agent收集成功轨迹）
    # 示例：从文件加载
    experience_file = config.knowledge.experience.get("raw_data_path", 
                                                       "data/knowledge/raw_trajectories.json")
    
    if os.path.exists(experience_file):
        with open(experience_file, "r") as f:
            trajectories = json.load(f)
        logger.info(f"Loaded {len(trajectories)} raw trajectories")
    else:
        logger.warning(f"Raw trajectories not found at {experience_file}")
        logger.info("Generating sample trajectories for demonstration...")
        trajectories = generate_sample_trajectories()
    
    # 为每条轨迹生成嵌入
    embeddings = []
    metadata = []
    
    for traj in trajectories:
        # 构建文本描述用于编码
        text = f"Instruction: {traj['instruction']}. Actions: {traj['action_summary']}"
        emb = encoder.encode(text, normalize_embeddings=True)
        embeddings.append(emb)
        
        meta = {
            "instruction": traj["instruction"],
            "action_summary": traj["action_summary"],
            "success": traj.get("success", True),
            "scene_type": traj.get("scene_type", "unknown"),
            "path_length": traj.get("path_length", 0),
            "summary": text[:200],
        }
        metadata.append(meta)
    
    # 构建FAISS索引
    embeddings = np.array(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    
    # 保存索引和元数据
    os.makedirs(os.path.dirname(config.knowledge.experience.index_path), exist_ok=True)
    faiss.write_index(index, config.knowledge.experience.index_path)
    
    with open(config.knowledge.experience.metadata_path, "w") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Experience index built: {index.ntotal} vectors, saved to {config.knowledge.experience.index_path}")


def build_scene_priors(config):
    """构建场景先验知识库"""
    logger.info("Building scene priors...")
    
    prior_path = config.knowledge.scene_prior.prior_path
    os.makedirs(os.path.dirname(prior_path), exist_ok=True)
    
    # 保存默认先验
    with open(prior_path, "w") as f:
        json.dump(DEFAULT_SCENE_PRIORS, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Scene priors saved to {prior_path}")
    logger.info(f"Scene types: {list(DEFAULT_SCENE_PRIORS.keys())}")
    
    # 可选：从Matterport3D场景标注扩展先验
    # TODO: 如果有MP3D的语义标注，可以自动提取物体布局统计


def generate_sample_trajectories(n=50):
    """生成示例轨迹（用于演示）"""
    templates = [
        {"instruction": "Walk to the kitchen and stop near the refrigerator", 
         "scene_type": "kitchen", "actions": "forward, forward, right, forward, stop"},
        {"instruction": "Go to the bedroom and wait by the bed",
         "scene_type": "bedroom", "actions": "forward, left, forward, forward, stop"},
        {"instruction": "Navigate to the bathroom and stop near the toilet",
         "scene_type": "bathroom", "actions": "forward, right, forward, left, forward, stop"},
        {"instruction": "Find the living room sofa and stop there",
         "scene_type": "living_room", "actions": "forward, forward, right, right, forward, stop"},
        {"instruction": "Go down the hallway and turn left at the end",
         "scene_type": "hallway", "actions": "forward, forward, forward, left, forward, stop"},
    ]
    
    trajectories = []
    for i in range(n):
        template = templates[i % len(templates)]
        trajectories.append({
            "instruction": template["instruction"],
            "action_summary": template["actions"],
            "scene_type": template["scene_type"],
            "success": True,
            "path_length": np.random.uniform(3, 15),
        })
    
    return trajectories


def main():
    parser = argparse.ArgumentParser(description="Build ToolRAG-Nav Knowledge Base")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--skip_experience", action="store_true", help="Skip building experience index")
    parser.add_argument("--skip_priors", action="store_true", help="Skip building scene priors")
    args = parser.parse_args()
    
    config = OmegaConf.load(args.config)
    
    if not args.skip_priors:
        build_scene_priors(config)
    
    if not args.skip_experience:
        build_experience_index(config)
    
    logger.info("Knowledge base construction complete!")


if __name__ == "__main__":
    main()
