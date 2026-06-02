"""
场景先验知识: 存储不同场景类型的典型物体布局和导航模式
"""

import os
import json
import logging
from typing import Dict, List, Optional

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


# 预定义的场景先验知识库
DEFAULT_SCENE_PRIORS = {
    "kitchen": {
        "description": "A room for cooking and food preparation",
        "typical_objects": ["stove", "refrigerator", "oven", "microwave", "sink", 
                           "counter", "cabinet", "dishwasher", "table", "chair"],
        "spatial_relations": [
            "stove is usually near the counter",
            "refrigerator is often against a wall near the counter",
            "sink is typically between the stove and refrigerator",
            "microwave is often on the counter or above the stove",
        ],
        "navigation_hints": [
            "Kitchens are often adjacent to dining rooms",
            "Look for counter surfaces as landmarks",
            "The stove and refrigerator are the most distinctive objects",
        ],
        "entry_connections": ["hallway", "dining_room", "living_room"],
    },
    "bedroom": {
        "description": "A room for sleeping and personal space",
        "typical_objects": ["bed", "nightstand", "wardrobe", "dresser", "lamp",
                           "mirror", "desk", "chair", "bookshelf"],
        "spatial_relations": [
            "nightstand is next to the bed",
            "wardrobe is usually against a wall",
            "dresser is often opposite the bed",
            "lamp is typically on the nightstand or dresser",
        ],
        "navigation_hints": [
            "The bed is the largest and most central object",
            "Wardrobes are usually near the room entrance",
            "Nightstands help locate the bed quickly",
        ],
        "entry_connections": ["hallway", "bathroom"],
    },
    "bathroom": {
        "description": "A room for personal hygiene",
        "typical_objects": ["toilet", "sink", "bathtub", "shower", "mirror",
                           "towel rack", "cabinet"],
        "spatial_relations": [
            "toilet is usually against a wall",
            "sink is often near the entrance",
            "bathtub/shower is typically in the far corner",
            "mirror is above the sink",
        ],
        "navigation_hints": [
            "Bathrooms are often small rooms off the hallway",
            "The toilet is the most distinctive landmark",
            "Bathrooms in homes are usually near bedrooms",
        ],
        "entry_connections": ["hallway", "bedroom"],
    },
    "living_room": {
        "description": "A room for relaxation and socializing",
        "typical_objects": ["sofa", "couch", "coffee table", "TV", "armchair",
                           "bookshelf", "lamp", "rug", "plant"],
        "spatial_relations": [
            "sofa faces the TV",
            "coffee table is in front of the sofa",
            "armchairs are near the sofa",
            "TV is against a wall opposite the sofa",
        ],
        "navigation_hints": [
            "The sofa and TV define the room layout",
            "Living rooms are usually the largest room on the floor",
            "Often connected to the hallway and kitchen",
        ],
        "entry_connections": ["hallway", "kitchen", "dining_room"],
    },
    "hallway": {
        "description": "A corridor connecting rooms",
        "typical_objects": ["door", "picture frame", "rug", "lamp", "console table"],
        "spatial_relations": [
            "doors lead to adjacent rooms",
            "hallway is a narrow passage",
            "pictures and lamps are on walls",
        ],
        "navigation_hints": [
            "Hallways connect most rooms",
            "Look for doors to find specific rooms",
            "Follow the hallway to explore the floor",
        ],
        "entry_connections": ["kitchen", "bedroom", "bathroom", "living_room", "dining_room"],
    },
    "dining_room": {
        "description": "A room for eating meals",
        "typical_objects": ["dining table", "chair", "cabinet", "chandelier",
                           "sideboard", "rug"],
        "spatial_relations": [
            "chairs surround the dining table",
            "cabinet/sideboard is against a wall",
            "chandelier hangs above the table",
        ],
        "navigation_hints": [
            "The dining table is the central landmark",
            "Often adjacent to the kitchen",
            "May be an open area connected to the living room",
        ],
        "entry_connections": ["hallway", "kitchen", "living_room"],
    },
    "office": {
        "description": "A room for work and study",
        "typical_objects": ["desk", "chair", "computer", "bookshelf", "filing cabinet",
                           "lamp", "printer"],
        "spatial_relations": [
            "desk chair faces the desk",
            "computer is on the desk",
            "bookshelf is against a wall",
        ],
        "navigation_hints": [
            "The desk and computer are the main landmarks",
            "Often a smaller room near the hallway",
            "Bookshelves help identify the room type",
        ],
        "entry_connections": ["hallway", "living_room"],
    },
}


class ScenePriorKnowledge:
    """
    场景先验知识库
    
    存储不同场景类型的:
    - 典型物体列表
    - 物体间空间关系
    - 导航提示
    - 房间连接关系
    """
    
    def __init__(self, config: OmegaConf):
        self.config = config
        self.prior_path = config.prior_path
        self.scene_types = config.scene_types
        
        # 加载或使用默认先验
        self.priors = self._load_priors()
        logger.info(f"Scene priors loaded: {len(self.priors)} scene types")
    
    def _load_priors(self) -> Dict:
        """加载场景先验知识"""
        if os.path.exists(self.prior_path):
            with open(self.prior_path, "r") as f:
                priors = json.load(f)
            logger.info(f"Loaded scene priors from {self.prior_path}")
            return priors
        else:
            logger.info(f"Using default scene priors ({len(DEFAULT_SCENE_PRIORS)} types)")
            return DEFAULT_SCENE_PRIORS
    
    def query(self, scene_type: str, target_object: str = None) -> Optional[Dict]:
        """
        查询场景先验
        
        Args:
            scene_type: 场景类型 (kitchen, bedroom, etc.)
            target_object: 可选的目标物体名
        
        Returns:
            场景先验信息字典
        """
        # 模糊匹配场景类型
        matched_type = self._match_scene_type(scene_type)
        if matched_type is None:
            return None
        
        prior = self.priors[matched_type]
        
        result = {
            "scene_type": matched_type,
            "description": prior["description"],
            "typical_objects": prior["typical_objects"],
            "navigation_hints": prior["navigation_hints"],
            "entry_connections": prior["entry_connections"],
        }
        
        # 如果有目标物体，返回相关的空间关系
        if target_object:
            target_lower = target_object.lower()
            relevant_relations = [
                rel for rel in prior["spatial_relations"]
                if target_lower in rel.lower()
            ]
            result["spatial_relations"] = relevant_relations if relevant_relations else prior["spatial_relations"]
            result["target_object"] = target_object
        else:
            result["spatial_relations"] = prior["spatial_relations"]
        
        return result
    
    def _match_scene_type(self, query: str) -> Optional[str]:
        """模糊匹配场景类型"""
        query_lower = query.lower()
        
        # 直接匹配
        if query_lower in self.priors:
            return query_lower
        
        # 关键词匹配
        alias_map = {
            "kitchen": ["kitchen", "cook", "烹饪", "厨房"],
            "bedroom": ["bedroom", "sleep", "睡觉", "卧室"],
            "bathroom": ["bathroom", "restroom", "washroom", "卫生间", "浴室"],
            "living_room": ["living room", "lounge", "客厅", "起居室"],
            "hallway": ["hallway", "corridor", "passage", "走廊", "过道"],
            "dining_room": ["dining room", "dining", "餐厅"],
            "office": ["office", "study", "work", "办公室", "书房"],
        }
        
        for scene_type, aliases in alias_map.items():
            if scene_type in self.priors:
                for alias in aliases:
                    if alias in query_lower:
                        return scene_type
        
        return None
    
    def save_priors(self, path: str = None):
        """保存场景先验到文件"""
        save_path = path or self.prior_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(self.priors, f, ensure_ascii=False, indent=2)
        logger.info(f"Scene priors saved to {save_path}")
    
    def get_all_scene_types(self) -> List[str]:
        """返回所有可用的场景类型"""
        return list(self.priors.keys())
