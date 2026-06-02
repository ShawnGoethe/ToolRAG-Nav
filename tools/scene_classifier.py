"""
场景分类工具: 基于CLIP的场景类型识别
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


# 场景类型及其描述文本
SCENE_PROMPTS = {
    "kitchen": "a kitchen with stove, refrigerator, and counter",
    "bedroom": "a bedroom with a bed and wardrobe",
    "bathroom": "a bathroom with toilet, sink, and shower",
    "living_room": "a living room with sofa and TV",
    "hallway": "a hallway or corridor with doors",
    "dining_room": "a dining room with a dining table and chairs",
    "office": "an office or study room with desk and computer",
    "garage": "a garage for parking vehicles",
}


class SceneClassifierTool(BaseTool):
    """
    场景分类工具
    
    识别当前观察的场景类型（厨房、卧室等）
    检索场景先验知识时需要此信息
    
    实现: CLIP zero-shot分类
    """
    
    @property
    def name(self) -> str:
        return "scene_classifier"
    
    @property
    def description(self) -> str:
        return ("Classify the current scene type (kitchen, bedroom, bathroom, etc.). "
                "Args: image. Returns: scene_type, confidence, all_scores.")
    
    def call(self, image=None, **kwargs) -> Dict:
        """执行场景分类"""
        self._lazy_init()
        
        if image is None:
            return {"scene_type": "unknown", "confidence": 0.0, "all_scores": {},
                    "summary": "No image provided"}
        
        try:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            
            # CLIP zero-shot分类
            scores = self._classify(image)
            
            if not scores:
                return {"scene_type": "unknown", "confidence": 0.0, "all_scores": {},
                        "summary": "Classification failed"}
            
            # 排序取top
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            top_scene = sorted_scores[0][0]
            top_score = sorted_scores[0][1]
            
            return {
                "scene_type": top_scene,
                "confidence": float(top_score),
                "all_scores": {k: float(v) for k, v in sorted_scores[:5]},
                "summary": f"Scene: {top_scene} (confidence: {top_score:.2f})",
            }
            
        except Exception as e:
            logger.error(f"Scene classification failed: {e}")
            return {"scene_type": "unknown", "confidence": 0.0, "all_scores": {},
                    "summary": f"Error: {str(e)}"}
    
    def _classify(self, image: Image.Image) -> Dict[str, float]:
        """使用CLIP进行zero-shot分类"""
        import torch
        
        if self._model is not None:
            texts = list(SCENE_PROMPTS.values())
            scene_names = list(SCENE_PROMPTS.keys())
            
            inputs = self._processor(
                text=texts, images=image, return_tensors="pt", padding=True
            )
            
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits_per_image[0]
                probs = torch.softmax(logits, dim=0)
            
            return {name: float(prob) for name, prob in zip(scene_names, probs)}
        
        return self._fallback_classify(image)
    
    def _fallback_classify(self, image: Image.Image) -> Dict[str, float]:
        """简单fallback：返回均匀分布"""
        n = len(SCENE_PROMPTS)
        return {name: 1.0 / n for name in SCENE_PROMPTS}
    
    def _init_model(self):
        """初始化CLIP模型"""
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
            
            model_name = self.config.model if hasattr(self.config, 'model') else "openai/clip-vit-base-patch32"
            self._model = CLIPModel.from_pretrained(model_name)
            self._processor = CLIPProcessor.from_pretrained(model_name)
            self._model.eval()
            logger.info(f"CLIP scene classifier loaded: {model_name}")
            
        except ImportError:
            logger.warning("transformers not available, using random classification")
            self._model = None
        except Exception as e:
            logger.warning(f"Failed to load CLIP: {e}, using fallback")
            self._model = None
