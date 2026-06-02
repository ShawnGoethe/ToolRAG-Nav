"""
自适应检索模块: 根据导航难度动态调整检索粒度
"""

import logging
from typing import Dict, List, Optional
from enum import Enum

import numpy as np
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


class RetrievalGranularity(Enum):
    """检索粒度级别"""
    COARSE = "coarse"     # 仅场景先验
    MEDIUM = "medium"     # 场景先验 + 经验轨迹
    FINE = "fine"         # 全部来源 + 工具验证


class AdaptiveRetriever:
    """
    自适应检索器
    
    核心机制:
    1. 难度估算: 基于剩余路径长度、动作置信度、stuck计数
    2. 粒度控制: coarse(难度<0.3) / medium(0.3-0.7) / fine(>0.7)
    3. 查询构建: 指令 + 当前观察描述 + 动作摘要
    """
    
    def __init__(self, config: OmegaConf, knowledge_base):
        self.config = config
        self.kb = knowledge_base
        
        # 难度估算权重
        self.w_remaining = config.difficulty.w_remaining_length
        self.w_confidence = config.difficulty.w_confidence
        self.w_stuck = config.difficulty.w_stuck_count
        
        # 粒度阈值
        self.coarse_threshold = config.difficulty.coarse_threshold
        self.fine_threshold = config.difficulty.fine_threshold
        
        # 检索间隔
        self.retrieval_interval = config.get("retrieval_interval", 5)
        
        # 查询编码器 (使用sentence-transformers)
        self.query_encoder = None
        self._init_query_encoder()
        
        # 统计信息
        self.stats = {
            "coarse_count": 0,
            "medium_count": 0,
            "fine_count": 0,
            "total_retrievals": 0,
        }
    
    def _init_query_encoder(self):
        """初始化查询编码器"""
        try:
            from sentence_transformers import SentenceTransformer
            self.query_encoder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Query encoder loaded: all-MiniLM-L6-v2")
        except ImportError:
            logger.warning("sentence-transformers not installed, using random embeddings")
            self.query_encoder = None
    
    def estimate_difficulty(self, remaining_length: float, confidence: float, 
                           stuck_count: int) -> float:
        """
        估算当前导航难度
        
        Args:
            remaining_length: 归一化的剩余路径长度 [0, 1]
            confidence: Agent当前动作置信度 [0, 1]
            stuck_count: 连续stuck步数
        
        Returns:
            difficulty: 导航难度 [0, 1]
        """
        # 归一化stuck_count
        stuck_normalized = min(1.0, stuck_count / 5.0)
        
        # 加权求和
        difficulty = (
            self.w_remaining * remaining_length +
            self.w_confidence * (1 - confidence) +  # 低置信度 → 高难度
            self.w_stuck * stuck_normalized
        )
        
        return float(np.clip(difficulty, 0.0, 1.0))
    
    def get_granularity(self, difficulty: float) -> RetrievalGranularity:
        """根据难度确定检索粒度"""
        if difficulty < self.coarse_threshold:
            return RetrievalGranularity.COARSE
        elif difficulty < self.fine_threshold:
            return RetrievalGranularity.MEDIUM
        else:
            return RetrievalGranularity.FINE
    
    def retrieve(self, query: str, difficulty: float, instruction: str = "",
                 current_position: np.ndarray = None) -> Dict:
        """
        执行自适应检索
        
        Args:
            query: 检索查询文本
            difficulty: 导航难度 [0, 1]
            instruction: 原始导航指令
            current_position: 当前Agent位置
        
        Returns:
            检索结果字典
        """
        granularity = self.get_granularity(difficulty)
        results = {}
        
        # 更新统计
        self.stats["total_retrievals"] += 1
        self.stats[f"{granularity.value}_count"] += 1
        
        logger.debug(f"Retrieval: granularity={granularity.value}, difficulty={difficulty:.3f}")
        
        # 编码查询
        query_embedding = self._encode_query(query)
        
        if granularity == RetrievalGranularity.COARSE:
            # 粗粒度: 仅检索场景先验
            results["scene_prior"] = self._retrieve_scene_prior(query, instruction)
        
        elif granularity == RetrievalGranularity.MEDIUM:
            # 中粒度: 场景先验 + 经验轨迹
            results["scene_prior"] = self._retrieve_scene_prior(query, instruction)
            results["experience"] = self._retrieve_experience(query_embedding)
        
        elif granularity == RetrievalGranularity.FINE:
            # 细粒度: 全部来源
            results["scene_prior"] = self._retrieve_scene_prior(query, instruction)
            results["experience"] = self._retrieve_experience(query_embedding)
            results["topological"] = self._retrieve_topological(current_position)
        
        return results
    
    def _encode_query(self, query: str) -> np.ndarray:
        """编码查询文本为向量"""
        if self.query_encoder is not None:
            return self.query_encoder.encode(query, normalize_embeddings=True)
        else:
            # fallback: 随机向量
            return np.random.randn(512).astype(np.float32)
    
    def _retrieve_scene_prior(self, query: str, instruction: str) -> Optional[Dict]:
        """检索场景先验"""
        # 从查询中提取场景类型和目标物体
        scene_type = self._extract_scene_type(query)
        target_object = self._extract_target_object(instruction)
        
        if self.kb.scene_priors is not None:
            return self.kb.retrieve_scene_prior(scene_type, target_object)
        return None
    
    def _retrieve_experience(self, query_embedding: np.ndarray) -> List[Dict]:
        """检索经验轨迹"""
        if self.kb.experience_enabled:
            return self.kb.retrieve_experience(
                query_embedding, 
                top_k=self.config.get("experience", {}).get("top_k", 3)
            )
        return []
    
    def _retrieve_topological(self, current_position: np.ndarray = None) -> Optional[Dict]:
        """检索拓扑记忆"""
        if self.kb.topological_memory is not None:
            return self.kb.retrieve_topological("", current_position)
        return None
    
    def _extract_scene_type(self, query: str) -> str:
        """从查询中提取场景类型"""
        scene_keywords = {
            "kitchen": ["kitchen", "cook", "stove", "refrigerator", "oven", "厨房"],
            "bedroom": ["bedroom", "bed", "closet", "dresser", "卧室", "床"],
            "bathroom": ["bathroom", "toilet", "shower", "sink", "浴室", "卫生间"],
            "living_room": ["living room", "sofa", "couch", "TV", "客厅"],
            "hallway": ["hallway", "corridor", "passage", "走廊", "过道"],
            "dining_room": ["dining room", "table", "chair", "dining", "餐厅"],
            "office": ["office", "desk", "computer", "bookshelf", "办公室"],
        }
        
        query_lower = query.lower()
        for scene_type, keywords in scene_keywords.items():
            for kw in keywords:
                if kw in query_lower:
                    return scene_type
        return "unknown"
    
    def _extract_target_object(self, instruction: str) -> Optional[str]:
        """从指令中提取目标物体"""
        # 简单的关键词提取
        target_patterns = [
            "go to the", "walk to the", "find the", "locate the",
            "head to the", "move to the", "go towards the",
        ]
        inst_lower = instruction.lower()
        for pattern in target_patterns:
            if pattern in inst_lower:
                idx = inst_lower.index(pattern) + len(pattern)
                target = instruction[idx:].split(".")[0].split(",")[0].strip()
                return target
        return None
    
    def get_stats(self) -> Dict:
        """获取检索统计信息"""
        total = self.stats["total_retrievals"]
        if total == 0:
            return self.stats
        
        self.stats["coarse_ratio"] = self.stats["coarse_count"] / total
        self.stats["medium_ratio"] = self.stats["medium_count"] / total
        self.stats["fine_ratio"] = self.stats["fine_count"] / total
        return self.stats
