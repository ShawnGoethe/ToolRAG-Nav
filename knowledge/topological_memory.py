"""
拓扑记忆: 在线构建的环境拓扑图
基于NetworkX实现，支持节点添加、边连接、最短路径查询
"""

import logging
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import networkx as nx
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


class TopologicalMemory:
    """
    拓扑记忆模块
    
    在导航过程中在线构建拓扑图 G=(V, E):
    - 节点: 访问过的视点, 附带视觉特征和文字描述
    - 边: 可通行的连接, 附带距离和转向信息
    
    支持:
    - 增量式图构建
    - 最近邻查询
    - 最短路径计算
    - 回溯支持
    """
    
    def __init__(self, config: OmegaConf):
        self.config = config
        self.edge_threshold = config.edge_threshold  # 两点间距离阈值(米)
        self.max_nodes = config.max_nodes
        self.feature_dim = config.node_feature_dim
        
        self.graph = None
    
    def init_graph(self) -> nx.DiGraph:
        """初始化空拓扑图"""
        self.graph = nx.DiGraph()
        return self.graph
    
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes() if self.graph else 0
    
    def num_edges(self) -> int:
        return self.graph.number_of_edges() if self.graph else 0
    
    def add_observation(self, position: np.ndarray, rotation: np.ndarray,
                       observation: Dict, step: int) -> int:
        """
        添加一个新观察点到拓扑图
        
        Args:
            position: 3D位置 [x, y, z]
            rotation: 旋转四元数 [x, y, z, w]
            observation: 观察字典 (含rgb, description等)
            step: 当前步数
        
        Returns:
            节点ID
        """
        if self.graph is None:
            self.init_graph()
        
        # 检查是否与已有节点过近
        nearest_node, nearest_dist = self._find_nearest(position)
        
        if nearest_node is not None and nearest_dist < 0.5:
            # 更新已有节点的观察信息
            self._update_node(nearest_node, observation, step)
            return nearest_node
        
        # 创建新节点
        node_id = self.graph.number_of_nodes()
        
        self.graph.add_node(
            node_id,
            position=np.array(position),
            rotation=np.array(rotation),
            description=observation.get("description", ""),
            scene_type=observation.get("scene_type", "unknown"),
            step=step,
            visit_count=1,
        )
        
        # 连接到最近的节点
        if nearest_node is not None and nearest_dist < self.edge_threshold:
            self.graph.add_edge(
                nearest_node, node_id,
                distance=nearest_dist,
            )
            self.graph.add_edge(
                node_id, nearest_node,
                distance=nearest_dist,
            )
        
        # 连接到上一个节点（如果存在）
        if node_id > 0 and self.graph.has_node(node_id - 1):
            prev_pos = self.graph.nodes[node_id - 1]["position"]
            dist = np.linalg.norm(np.array(position) - prev_pos)
            if dist < self.edge_threshold and not self.graph.has_edge(node_id - 1, node_id):
                self.graph.add_edge(node_id - 1, node_id, distance=dist)
                self.graph.add_edge(node_id, node_id - 1, distance=dist)
        
        # 限制节点数量
        if self.graph.number_of_nodes() > self.max_nodes:
            self._prune_old_nodes()
        
        return node_id
    
    def find_nearest_node(self, position: np.ndarray) -> Optional[Dict]:
        """查找距离给定位置最近的节点"""
        node_id, dist = self._find_nearest(position)
        if node_id is not None:
            node_data = dict(self.graph.nodes[node_id])
            node_data["node_id"] = node_id
            node_data["distance"] = dist
            return node_data
        return None
    
    def shortest_path(self, source: int, target: int) -> Optional[List[int]]:
        """计算两节点间的最短路径"""
        try:
            return nx.shortest_path(self.graph, source, target, weight="distance")
        except nx.NetworkXNoPath:
            return None
    
    def get_backtrack_path(self, current_node: int, target_node: int) -> Optional[List[int]]:
        """获取回溯路径（从当前节点回到目标节点）"""
        return self.shortest_path(current_node, target_node)
    
    def get_node_descriptions(self) -> List[str]:
        """获取所有节点的文字描述"""
        if self.graph is None:
            return []
        return [
            self.graph.nodes[n].get("description", "")
            for n in self.graph.nodes()
        ]
    
    def _find_nearest(self, position: np.ndarray) -> Tuple[Optional[int], float]:
        """找到距离position最近的节点"""
        if self.graph is None or self.graph.number_of_nodes() == 0:
            return None, float("inf")
        
        min_dist = float("inf")
        nearest = None
        
        for node_id in self.graph.nodes():
            node_pos = self.graph.nodes[node_id]["position"]
            dist = np.linalg.norm(np.array(position) - node_pos)
            if dist < min_dist:
                min_dist = dist
                nearest = node_id
        
        return nearest, min_dist
    
    def _update_node(self, node_id: int, observation: Dict, step: int):
        """更新已有节点的观察信息"""
        if self.graph is None or not self.graph.has_node(node_id):
            return
        
        self.graph.nodes[node_id]["visit_count"] += 1
        self.graph.nodes[node_id]["step"] = step
        if observation.get("description"):
            self.graph.nodes[node_id]["description"] = observation["description"]
    
    def _prune_old_nodes(self):
        """删除最早访问的节点以控制图大小"""
        if self.graph is None:
            return
        
        # 删除访问步数最早的节点
        nodes_by_step = sorted(
            self.graph.nodes(),
            key=lambda n: self.graph.nodes[n].get("step", 0)
        )
        
        nodes_to_remove = nodes_by_step[:len(nodes_by_step) - self.max_nodes + 50]
        self.graph.remove_nodes_from(nodes_to_remove)
        logger.debug(f"Pruned {len(nodes_to_remove)} old nodes from topological graph")
