"""
深度估计工具: 基于DepthAnything，估计当前观察的深度信息
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class DepthEstimationTool(BaseTool):
    """
    深度估计工具
    
    从RGB图像估计逐像素深度，判断前方可通行性
    返回可通行方向和障碍物距离信息
    
    实现: DepthAnything-V2
    """
    
    @property
    def name(self) -> str:
        return "depth_estimation"
    
    @property
    def description(self) -> str:
        return ("Estimate depth from the current view to identify navigable directions "
                "and obstacle distances. Args: image. "
                "Returns: navigable_directions, min_forward_distance, obstacle_summary.")
    
    def call(self, image=None, **kwargs) -> Dict:
        """
        执行深度估计
        
        Args:
            image: PIL Image 或 numpy array
        
        Returns:
            {
                "navigable": {"forward": bool, "left": bool, "right": bool},
                "min_forward_distance": float,  # 米
                "depth_map_shape": tuple,
                "obstacle_summary": str,
            }
        """
        self._lazy_init()
        
        if image is None:
            return {
                "navigable": {"forward": True, "left": True, "right": True},
                "min_forward_distance": 10.0,
                "depth_map_shape": None,
                "obstacle_summary": "No image provided",
            }
        
        try:
            depth_map = self._estimate_depth(image)
            result = self._analyze_navigability(depth_map, image)
            return result
        except Exception as e:
            logger.error(f"Depth estimation failed: {e}")
            return {
                "navigable": {"forward": True, "left": True, "right": True},
                "min_forward_distance": 10.0,
                "depth_map_shape": None,
                "obstacle_summary": f"Error: {str(e)}",
            }
    
    def _estimate_depth(self, image) -> np.ndarray:
        """调用DepthAnything估计深度"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        if self._model is not None:
            import torch
            from depth_anything_v2.dpt import DepthAnythingV2
            
            img = np.array(image)
            depth = self._model.infer_image(img)
            return depth
        
        # Fallback: 基于图像梯度的简单深度估计
        return self._fallback_depth(image)
    
    def _fallback_depth(self, image) -> np.ndarray:
        """简单的基于梯度的伪深度估计"""
        if isinstance(image, Image.Image):
            img = np.array(image.convert("L")).astype(float)
        else:
            img = np.array(image).astype(float)
            if len(img.shape) == 3:
                img = img.mean(axis=2)
        
        h, w = img.shape
        # 简单模拟: 上方(远处)深度大, 下方(近处)深度小
        y_coords = np.linspace(0, 1, h).reshape(-1, 1)
        depth = (1 - y_coords) * np.ones((1, w)) * self.config.max_depth
        
        # 加上亮度作为纹理
        brightness = img / 255.0 * 2
        depth = depth * (0.5 + 0.5 * brightness)
        
        return depth.astype(np.float32)
    
    def _analyze_navigability(self, depth_map: np.ndarray, image) -> Dict:
        """分析深度图判断可通行方向"""
        h, w = depth_map.shape[:2]
        threshold = self.config.navigable_threshold
        
        # 将图像分为左/中/右三个区域
        third_w = w // 3
        
        # 取每个区域中间行的深度值（简化分析）
        mid_row = h // 2
        lower_rows = depth_map[mid_row:, :, ] if depth_map.ndim >= 2 else depth_map[mid_row:]
        
        if depth_map.ndim >= 2:
            left_depth = depth_map[mid_row:, :third_w].mean()
            center_depth = depth_map[mid_row:, third_w:2*third_w].mean()
            right_depth = depth_map[mid_row:, 2*third_w:].mean()
        else:
            # 1D fallback
            left_depth = np.mean(depth_map[mid_row:][:third_w])
            center_depth = np.mean(depth_map[mid_row:][third_w:2*third_w])
            right_depth = np.mean(depth_map[mid_row:][2*third_w:])
        
        navigable = {
            "forward": center_depth > threshold,
            "left": left_depth > threshold,
            "right": right_depth > threshold,
        }
        
        min_forward = float(center_depth)
        
        # 构建摘要
        nav_dirs = [d for d, ok in navigable.items() if ok]
        blocked = [d for d, ok in navigable.items() if not ok]
        
        summary_parts = []
        if nav_dirs:
            summary_parts.append(f"Navigable: {', '.join(nav_dirs)}")
        if blocked:
            summary_parts.append(f"Blocked: {', '.join(blocked)}")
        summary_parts.append(f"Forward distance: {min_forward:.1f}m")
        
        return {
            "navigable": navigable,
            "min_forward_distance": min_forward,
            "depth_map_shape": depth_map.shape,
            "obstacle_summary": "; ".join(summary_parts),
        }
    
    def _init_model(self):
        """初始化DepthAnything模型"""
        try:
            import torch
            from depth_anything_v2.dpt import DepthAnythingV2
            
            model_configs = {
                'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
                'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            }
            
            encoder = "vits"  # 使用small版本
            self._model = DepthAnythingV2(**model_configs[encoder])
            self._model.load_state_dict(torch.load(f"checkpoints/depth_anything_v2_{encoder}.pth"))
            self._model.eval()
            logger.info(f"DepthAnything-V2 ({encoder}) loaded successfully")
            
        except ImportError:
            logger.warning("DepthAnything-V2 not available, using gradient-based fallback")
            self._model = None
        except Exception as e:
            logger.warning(f"Failed to load DepthAnything: {e}, using fallback")
            self._model = None
