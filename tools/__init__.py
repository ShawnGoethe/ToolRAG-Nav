"""
工具模块: 工具注册表 + 各工具实现
"""

import logging
from typing import Dict, Any, Optional

from omegaconf import OmegaConf

from tools.visual_grounding import VisualGroundingTool
from tools.depth_estimation import DepthEstimationTool
from tools.map_builder import MapBuilderTool
from tools.path_planner import PathPlannerTool
from tools.object_detector import ObjectDetectorTool
from tools.scene_classifier import SceneClassifierTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    工具注册表 - 管理所有可用工具的注册、查询和调用
    
    每个工具实现 base_tool.BaseTool 接口:
    - name: 工具名称
    - description: 工具描述
    - call(*args, **kwargs): 执行工具
    - is_available(): 检查工具是否可用
    """
    
    def __init__(self, config: OmegaConf):
        self.config = config
        self.tools: Dict[str, Any] = {}
        
        # 注册所有工具
        self._register_tools()
    
    def _register_tools(self):
        """根据配置注册可用工具"""
        tool_configs = {
            "visual_grounding": (VisualGroundingTool, self.config.visual_grounding),
            "depth_estimation": (DepthEstimationTool, self.config.depth_estimation),
            "map_builder": (MapBuilderTool, self.config.map_builder),
            "path_planner": (PathPlannerTool, self.config.path_planner),
            "object_detector": (ObjectDetectorTool, self.config.object_detector),
            "scene_classifier": (SceneClassifierTool, self.config.scene_classifier),
        }
        
        for tool_name, (tool_class, tool_config) in tool_configs.items():
            if tool_config.enabled:
                try:
                    tool_instance = tool_class(tool_config)
                    self.tools[tool_name] = tool_instance
                    logger.info(f"Tool registered: {tool_name}")
                except Exception as e:
                    logger.warning(f"Failed to register tool [{tool_name}]: {e}")
    
    def call(self, tool_name: str, *args, **kwargs) -> Any:
        """调用指定工具"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool [{tool_name}] not found in registry")
        return self.tools[tool_name].call(*args, **kwargs)
    
    def is_available(self, tool_name: str) -> bool:
        """检查工具是否可用"""
        return tool_name in self.tools and self.tools[tool_name].is_available()
    
    def get_descriptions(self) -> str:
        """获取所有可用工具的描述"""
        descs = []
        for name, tool in self.tools.items():
            if tool.is_available():
                descs.append(f"  - Tool[{name}]: {tool.description}")
        return "\n".join(descs)
    
    def get_tool_info(self) -> Dict[str, Dict]:
        """获取所有工具的信息"""
        return {
            name: {
                "description": tool.description,
                "available": tool.is_available(),
            }
            for name, tool in self.tools.items()
        }
