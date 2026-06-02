"""
工具函数
"""

import os
import json
import logging
from typing import Dict, List, Any
from datetime import datetime

logger = logging.getLogger(__name__)


def setup_logging(log_dir: str = "logs/", level: str = "INFO"):
    """设置日志"""
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"toolrag_nav_{timestamp}.log")
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    
    return log_file


def save_config(config, save_path: str):
    """保存配置文件"""
    from omegaconf import OmegaConf
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    OmegaConf.save(config, save_path)
    logger.info(f"Config saved to {save_path}")


def count_parameters(model) -> int:
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
