"""
目标检测工具: 基于YOLO-World的开放词汇目标检测
"""

import logging
from typing import Dict, List

import numpy as np
from PIL import Image

from tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class ObjectDetectorTool(BaseTool):
    """
    目标检测工具
    
    检测当前观察中的所有物体
    返回物体类别、位置和置信度
    
    实现: YOLO-World (开放词汇检测)
    """
    
    @property
    def name(self) -> str:
        return "object_detector"
    
    @property
    def description(self) -> str:
        return ("Detect all objects in the current view. "
                "Args: image, categories (optional list). "
                "Returns: detected_objects, object_summary.")
    
    def call(self, image=None, categories: List[str] = None, **kwargs) -> Dict:
        """执行目标检测"""
        self._lazy_init()
        
        if image is None:
            return {"detected_objects": [], "object_summary": "No image provided"}
        
        try:
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image)
            else:
                pil_image = image
            
            if self._model is not None:
                results = self._detect_yoloworld(pil_image, categories)
            else:
                results = self._fallback_detect(pil_image, categories)
            
            # 构建摘要
            obj_names = [r["name"] for r in results]
            unique_objs = list(set(obj_names))
            summary = f"Detected {len(results)} objects: {', '.join(unique_objs[:10])}"
            
            return {
                "detected_objects": results,
                "object_summary": summary,
            }
            
        except Exception as e:
            logger.error(f"Object detection failed: {e}")
            return {"detected_objects": [], "object_summary": f"Error: {str(e)}"}
    
    def _detect_yoloworld(self, image, categories) -> List[Dict]:
        """使用YOLO-World检测"""
        import torch
        
        if categories:
            self._model.set_classes(categories)
        
        results = self._model.predict(image)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                detections.append({
                    "name": result.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "bbox": box.xyxy.tolist()[0] if box.xyxy.numel() > 0 else [],
                })
        
        return detections
    
    def _fallback_detect(self, image, categories) -> List[Dict]:
        """Fallback检测"""
        # 使用CLIP zero-shot分类
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
            
            if not hasattr(self, '_clip_model'):
                self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            
            default_categories = [
                "table", "chair", "bed", "sofa", "refrigerator", "stove",
                "toilet", "sink", "door", "window", "TV", "lamp",
                "bookshelf", "cabinet", "desk", "wardrobe",
            ]
            cats = categories or default_categories
            
            inputs = self._clip_processor(
                text=cats, images=image, return_tensors="pt", padding=True
            )
            
            with torch.no_grad():
                outputs = self._clip_model(**inputs)
                probs = outputs.logits_per_image[0].softmax(dim=0)
            
            results = []
            threshold = self.config.confidence_threshold
            for i, cat in enumerate(cats):
                if probs[i] > threshold:
                    results.append({
                        "name": cat,
                        "confidence": float(probs[i]),
                        "bbox": [],  # CLIP不提供位置
                    })
            
            return results
            
        except Exception as e:
            logger.debug(f"CLIP fallback failed: {e}")
            return []
    
    def _init_model(self):
        """初始化YOLO-World模型"""
        try:
            from ultralytics import YOLO
            self._model = YOLO("yolov8s-world.pt")
            logger.info("YOLO-World model loaded successfully")
        except ImportError:
            logger.warning("ultralytics not available, using CLIP fallback")
            self._model = None
        except Exception as e:
            logger.warning(f"Failed to load YOLO-World: {e}, using fallback")
            self._model = None
