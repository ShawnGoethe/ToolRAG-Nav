"""
VLN-CE环境封装: 封装Habitat模拟器接口
"""

import os
import logging
from typing import Dict, Optional, Any

import numpy as np
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


class VLNCEEnvironment:
    """
    VLN-CE环境封装
    
    封装Habitat-sim的VLN-CE任务环境，提供统一接口:
    - reset(): 重置环境
    - get_observation(): 获取当前观察
    - step(action): 执行动作
    - get_agent_state(): 获取Agent状态
    """
    
    def __init__(self, config: OmegaConf):
        self.config = config
        self.env = None
        self.current_episode = None
    
    def setup(self):
        """初始化Habitat环境"""
        try:
            import habitat
            from habitat.config.default import get_agent_config
            from habitat.tasks.nav.nav import NavigationEpisode
            
            config = habitat.get_config(
                config_paths=self.config.task_config,
                overrides=[
                    f"habitat.dataset.data_path={self.config.data_dir}",
                ],
            )
            
            self.env = habitat.Env(config=config)
            logger.info("Habitat VLN-CE environment initialized")
            
        except ImportError:
            logger.warning("Habitat not available, using mock environment")
            self.env = MockEnvironment()
    
    def reset(self, episode_idx: int = None):
        """重置环境到指定episode"""
        if self.env is None:
            self.setup()
        
        if episode_idx is not None:
            self.env.episode_iterator = iter([episode_idx])
        
        obs = self.env.reset()
        self.current_episode = self.env.current_episode
        return self._process_observation(obs)
    
    def get_observation(self) -> Dict:
        """获取当前观察"""
        if hasattr(self.env, 'get_observation'):
            obs = self.env.get_observation()
        else:
            # Habitat不直接支持此接口，需要缓存上次观察
            obs = self._last_obs if hasattr(self, '_last_obs') else {}
        
        return self._process_observation(obs)
    
    def step(self, action: int) -> Dict:
        """
        执行动作
        
        Args:
            action: 动作ID
                0 = move_forward
                1 = turn_left
                2 = turn_right
                3 = look_up
                4 = look_down
                5 = stop
        
        Returns:
            观察字典
        """
        obs = self.env.step(action)
        self._last_obs = obs
        return self._process_observation(obs)
    
    def get_agent_state(self) -> Dict:
        """获取Agent的当前状态（位置+朝向）"""
        if self.env is None:
            return {"position": np.zeros(3), "rotation": np.array([0, 0, 0, 1])}
        
        try:
            agent = self.env.sim.get_agent(0)
            state = agent.get_state()
            return {
                "position": state.position.tolist() if hasattr(state, 'position') else np.zeros(3),
                "rotation": state.rotation.tolist() if hasattr(state, 'rotation') else np.array([0, 0, 0, 1]),
            }
        except Exception as e:
            logger.debug(f"Failed to get agent state: {e}")
            return {"position": np.zeros(3), "rotation": np.array([0, 0, 0, 1])}
    
    def get_episode_info(self) -> Dict:
        """获取当前episode的信息"""
        if self.current_episode is None:
            return {}
        
        info = {}
        if hasattr(self.current_episode, 'instruction'):
            info["instruction"] = self.current_episode.instruction
        if hasattr(self.current_episode, 'goals'):
            info["goals"] = self.current_episode.goals
        if hasattr(self.current_episode, 'shortest_path'):
            info["shortest_path_length"] = self.current_episode.info.get(
                'geodesic_distance', 0
            )
        
        return info
    
    def _process_observation(self, obs: Dict) -> Dict:
        """处理Habitat观察，提取所需信息"""
        if not obs:
            return {"rgb": None, "depth": None, "description": "", "gps": None, "compass": None}
        
        processed = {}
        
        # RGB图像
        if "rgb" in obs:
            rgb = obs["rgb"]
            if hasattr(rgb, 'cpu'):
                rgb = rgb.cpu().numpy()
            processed["rgb"] = rgb
        elif "agent_image" in obs:
            processed["rgb"] = obs["agent_image"]
        else:
            processed["rgb"] = None
        
        # 深度图
        if "depth" in obs:
            depth = obs["depth"]
            if hasattr(depth, 'cpu'):
                depth = depth.cpu().numpy()
            processed["depth"] = depth
        else:
            processed["depth"] = None
        
        # GPS和指南针
        if "gps" in obs:
            processed["gps"] = obs["gps"]
        if "compass" in obs:
            processed["compass"] = obs["compass"]
        
        # 生成简单描述
        processed["description"] = self._generate_description(obs)
        
        return processed
    
    def _generate_description(self, obs: Dict) -> str:
        """根据观察生成文字描述"""
        # 简单描述，实际可由MLLM生成
        parts = []
        
        if "gps" in obs:
            gps = obs["gps"]
            if hasattr(gps, 'tolist'):
                gps = gps.tolist()
            parts.append(f"GPS: {gps}")
        
        if "compass" in obs:
            compass = obs["compass"]
            if hasattr(compass, 'item'):
                compass = compass.item()
            parts.append(f"heading: {compass:.2f}rad")
        
        return "; ".join(parts) if parts else "No description available"
    
    def close(self):
        """关闭环境"""
        if self.env is not None:
            self.env.close()
    
    def __del__(self):
        self.close()


class MockEnvironment:
    """Mock环境用于调试（不依赖Habitat）"""
    
    def __init__(self):
        self.step_count = 0
        self._obs = {
            "rgb": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            "depth": np.random.rand(480, 640).astype(np.float32),
            "gps": np.array([0.0, 0.0, 0.0]),
            "compass": np.array([0.0]),
        }
        logger.info("Using MockEnvironment for debugging")
    
    def reset(self):
        self.step_count = 0
        return self._obs
    
    def step(self, action):
        self.step_count += 1
        return self._obs
    
    def close(self):
        pass
