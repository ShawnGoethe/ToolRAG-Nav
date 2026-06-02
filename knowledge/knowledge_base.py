"""
多源知识库: 拓扑记忆 + 经验轨迹 + 场景先验
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any

import numpy as np
from omegaconf import OmegaConf

from knowledge.topological_memory import TopologicalMemory
from knowledge.scene_priors import ScenePriorKnowledge

logger = logging.getLogger(__name__)


class MultiSourceKnowledgeBase:
    """
    多源知识库管理器
    
    三大知识来源:
    1. 拓扑记忆 (Topological Memory) - 在线构建的环境拓扑图
    2. 经验轨迹 (Experiential Trajectories) - 历史成功导航记录
    3. 场景先验 (Scene Priors) - 外部场景布局常识
    """
    
    def __init__(self, config: OmegaConf):
        self.config = config
        
        # 拓扑记忆
        self.topological_memory = None
        if config.topological.enabled:
            self.topological_memory = TopologicalMemory(config.topological)
            logger.info("Topological memory: enabled")
        
        # 经验轨迹索引
        self.experience_index = None
        self.experience_metadata = []
        self.experience_enabled = config.experience.enabled
        if config.experience.enabled:
            self._load_experience_index(config.experience)
            logger.info(f"Experience trajectories: enabled ({len(self.experience_metadata)} records)")
        
        # 场景先验
        self.scene_priors = None
        self.scene_prior_enabled = config.scene_prior.enabled
        if config.scene_prior.enabled:
            self.scene_priors = ScenePriorKnowledge(config.scene_prior)
            logger.info("Scene priors: enabled")
    
    def active_sources(self) -> List[str]:
        """返回当前激活的知识来源"""
        sources = []
        if self.topological_memory is not None:
            sources.append("topological")
        if self.experience_enabled:
            sources.append("experience")
        if self.scene_prior_enabled:
            sources.append("scene_prior")
        return sources
    
    def retrieve_scene_prior(self, scene_type: str, target_object: str = None) -> Optional[Dict]:
        """检索场景先验知识"""
        if not self.scene_prior_enabled or self.scene_priors is None:
            return None
        return self.scene_priors.query(scene_type, target_object)
    
    def retrieve_experience(self, query_embedding: np.ndarray, top_k: int = 3, 
                            threshold: float = 0.6) -> List[Dict]:
        """检索相似经验轨迹"""
        if not self.experience_enabled or self.experience_index is None:
            return []
        
        import faiss
        query = query_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.experience_index.search(query, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.experience_metadata) and dist >= threshold:
                results.append(self.experience_metadata[idx])
        
        return results
    
    def retrieve_topological(self, query: str, current_position: np.ndarray = None) -> Optional[Dict]:
        """检索拓扑记忆信息"""
        if self.topological_memory is None:
            return None
        
        info = {
            "num_nodes": self.topological_memory.num_nodes(),
            "num_edges": self.topological_memory.num_edges(),
        }
        
        if current_position is not None:
            nearest = self.topological_memory.find_nearest_node(current_position)
            info["nearest_node"] = nearest
        
        return info
    
    def _load_experience_index(self, config: OmegaConf):
        """加载经验轨迹的FAISS索引和元数据"""
        import faiss
        
        index_path = config.index_path
        meta_path = config.metadata_path
        
        if os.path.exists(index_path) and os.path.exists(meta_path):
            self.experience_index = faiss.read_index(index_path)
            with open(meta_path, "r") as f:
                self.experience_metadata = json.load(f)
            logger.info(f"Loaded experience index: {self.experience_index.ntotal} vectors")
        else:
            logger.warning(f"Experience index not found at {index_path}. "
                          f"Run build_knowledge_base.py first.")
            # 创建空索引
            self.experience_index = faiss.IndexFlatIP(512)  # CLIP embedding dim
            self.experience_metadata = []
    
    def save_experience_index(self, config: OmegaConf = None):
        """保存经验轨迹索引"""
        import faiss
        
        cfg = config or self.config.experience
        if self.experience_index is not None:
            os.makedirs(os.path.dirname(cfg.index_path), exist_ok=True)
            faiss.write_index(self.experience_index, cfg.index_path)
            with open(cfg.metadata_path, "w") as f:
                json.dump(self.experience_metadata, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved experience index: {self.experience_index.ntotal} vectors")
