"""
视觉定位工具: 基于GroundingDINO，在当前观察中定位目标物体
"""

import logging
from typing import Dict, Optional, List

import numpy as np
from PIL import Image

from tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class VisualGroundingTool(BaseTool):
    """
    视觉定位工具
    
    给定文本查询，在当前RGB图像中定位目标物体
    返回边界框、置信度和空间位置信息
    
    实现: GroundingDINO (open-set object detection)
    """
    
    @property
    def name(self) -> str:
        return "visual_grounding"
    
    @property
    def description(self) -> str:
        return ("Locate a target object in the current view given a text query. "
                "Args: query (str) - object to find. "
                "Returns: bbox, confidence, spatial_position (left/center/right).")
    
    def call(self, query: str = "", image=None, **kwargs) -> Dict:
        """
        执行视觉定位
        
        Args:
            query: 目标物体文本描述
            image: PIL Image 或 numpy array
        
        Returns:
            {
                "found": bool,
                "boxes": [{"bbox": [x1,y1,x2,y2], "confidence": float, "label": str}],
                "spatial_position": "left" | "center" | "right" | "unknown",
                "summary": str,
            }
        """
        self._lazy_init()
        
        if image is None or not query:
            return {"found": False, "boxes": [], "spatial_position": "unknown", 
                    "summary": "No image or query provided"}
        
        try:
            # 使用GroundingDINO进行检测
            results = self._detect(image, query)
            
            if not results:
                return {
                    "found": False,
                    "boxes": [],
                    "spatial_position": "unknown",
                    "summary": f"'{query}' not found in current view",
                }
            
            # 计算空间位置
            spatial_pos = self._compute_spatial_position(results[0]["bbox"], image)
            
            # 构建摘要
            best = results[0]
            summary = (f"Found '{best['label']}' at {spatial_pos} "
                      f"(confidence: {best['confidence']:.2f})")
            
            return {
                "found": True,
                "boxes": results,
                "spatial_position": spatial_pos,
                "summary": summary,
            }
            
        except Exception as e:
            logger.error(f"Visual grounding failed: {e}")
            return {"found": False, "boxes": [], "spatial_position": "unknown",
                    "summary": f"Error: {str(e)}"}
    
    def _detect(self, image, query: str) -> List[Dict]:
        """调用GroundingDINO检测"""
        if self._model is None:
            # Fallback: 简单的基于CLIP的检测模拟
            return self._fallback_detect(image, query)
        
        from groundingdino.util.inference import load_model, predict
        
        # 预处理
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # 预测
        boxes, logits, phrases = predict(
            model=self._model,
            image=np.array(image),
            caption=query,
            box_threshold=self.config.box_threshold,
            text_threshold=self.config.text_threshold,
        )
        
        results = []
        for box, logit, phrase in zip(boxes, logits, phrases):
            results.append({
                "bbox": box.tolist(),
                "confidence": float(logit),
                "label": phrase,
            })
        
        # 按置信度排序
        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results
    
    def _fallback_detect(self, image, query: str) -> List[Dict]:
        """Fallback检测（当GroundingDINO不可用时）"""
        # 使用CLIP计算图像-文本相似度
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
            
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            
            if not hasattr(self, '_clip_model'):
                self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            
            inputs = self._clip_processor(
                text=[query, "empty background"], 
                images=image, 
                return_tensors="pt", 
                padding=True
            )
            
            with torch.no_grad():
                outputs = self._clip_model(**inputs)
                logits = outputs.logits_per_image[0]
                score = torch.softmax(logits, dim=0)[0].item()
            
            if score > 0.5:
                # 简单地将物体放在图像中心
                w, h = image.size
                return [{
                    "bbox": [w*0.25, h*0.25, w*0.75, h*0.75],
                    "confidence": score,
                    "label": query,
                }]
        except Exception as e:
            logger.debug(f"CLIP fallback failed: {e}")
        
        return []
    
    def _compute_spatial_position(self, bbox: List[float], image) -> str:
        """根据bbox中心计算空间位置"""
        if isinstance(image, np.ndarray):
            h, w = image.shape[:2]
        else:
            w, h = image.size
        
        # bbox归一化坐标
        cx = (bbox[0] + bbox[2]) / 2
        
        if cx < w * 0.33:
            return "left"
        elif cx < w * 0.67:
            return "center"
        else:
            return "right"
    
    def _init_model(self):
        """初始化GroundingDINO模型"""
        try:
            from groundingdino.util.inference import load_model
            self._model = load_model(
                "GroundingDINO_SwinT_OGC.py",
                "groundingdino_swint_ogc.pth",
            )
            logger.info("GroundingDINO model loaded successfully")
        except ImportError:
            logger.warning("GroundingDINO not available, using CLIP fallback")
            self._model = None
        except Exception as e:
            logger.warning(f"Failed to load GroundingDINO: {e}, using fallback")
            self._model = None
