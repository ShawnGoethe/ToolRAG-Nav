"""
工具基类
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseTool(ABC):
    """所有工具的基类"""
    
    def __init__(self, config):
        self.config = config
        self._model = None
        self._initialized = False
    
    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称"""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """工具描述（给Agent看的）"""
        pass
    
    @abstractmethod
    def call(self, *args, **kwargs) -> Dict:
        """执行工具，返回结果字典"""
        pass
    
    def is_available(self) -> bool:
        """检查工具是否可用"""
        return self._initialized
    
    def _lazy_init(self):
        """延迟初始化（首次调用时加载模型）"""
        if not self._initialized:
            self._init_model()
            self._initialized = True
    
    def _init_model(self):
        """子类实现：加载模型"""
        pass
