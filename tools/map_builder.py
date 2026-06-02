"""
拓扑地图构建工具: 更新和查询拓扑图
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class MapBuilderTool(BaseTool):
    """
    拓扑地图构建工具
    
    支持操作:
    - add: 添加新节点
    - check_position: 查询当前位置在图中的位置
    - get_neighbors: 获取相邻节点
    - backtrack: 获取回溯路径
    - summary: 获取图概要
    """
    
    @property
    def name(self) -> str:
        return "map_builder"
    
    @property
    def description(self) -> str:
        return ("Build and query the topological map of explored areas. "
                "Args: action (add|check_position|get_neighbors|backtrack|summary), "
                "position, graph. Returns: map information.")
    
    def call(self, action: str = "summary", graph=None, position=None, **kwargs) -> Dict:
        """执行地图操作"""
        self._lazy_init()
        
        if graph is None:
            return {"action": action, "result": "No graph provided"}
        
        try:
            if action == "add":
                return self._add_node(graph, position, kwargs)
            elif action == "check_position":
                return self._check_position(graph, position)
            elif action == "get_neighbors":
                return self._get_neighbors(graph, kwargs.get("node_id", 0))
            elif action == "backtrack":
                return self._backtrack(graph, position, kwargs.get("target_node", 0))
            elif action == "summary":
                return self._summary(graph)
            else:
                return {"action": action, "result": f"Unknown action: {action}"}
        except Exception as e:
            return {"action": action, "error": str(e)}
    
    def _add_node(self, graph, position, kwargs) -> Dict:
        """添加新节点到图"""
        if position is None:
            return {"action": "add", "result": "No position provided"}
        
        node_id = graph.number_of_nodes()
        graph.add_node(
            node_id,
            position=np.array(position),
            description=kwargs.get("description", ""),
            step=kwargs.get("step", 0),
        )
        return {"action": "add", "node_id": node_id, "total_nodes": graph.number_of_nodes()}
    
    def _check_position(self, graph, position) -> Dict:
        """查询当前位置最近的节点"""
        if position is None:
            return {"action": "check_position", "result": "No position provided"}
        
        position = np.array(position)
        min_dist = float("inf")
        nearest = None
        
        for node_id in graph.nodes():
            node_pos = graph.nodes[node_id]["position"]
            dist = np.linalg.norm(position - node_pos)
            if dist < min_dist:
                min_dist = dist
                nearest = node_id
        
        if nearest is not None:
            node_data = dict(graph.nodes[nearest])
            node_data["node_id"] = nearest
            node_data["distance"] = float(min_dist)
            return {"action": "check_position", "nearest_node": node_data}
        
        return {"action": "check_position", "result": "No nodes in graph"}
    
    def _get_neighbors(self, graph, node_id: int) -> Dict:
        """获取节点的邻居"""
        if not graph.has_node(node_id):
            return {"action": "get_neighbors", "result": f"Node {node_id} not found"}
        
        neighbors = list(graph.neighbors(node_id))
        neighbor_info = []
        for n in neighbors:
            nd = dict(graph.nodes[n])
            nd["node_id"] = n
            if graph.has_edge(node_id, n):
                nd["distance"] = graph.edges[node_id, n].get("distance", 0)
            neighbor_info.append(nd)
        
        return {"action": "get_neighbors", "node_id": node_id, "neighbors": neighbor_info}
    
    def _backtrack(self, graph, position, target_node: int) -> Dict:
        """计算回溯路径"""
        import networkx as nx
        
        if position is None:
            return {"action": "backtrack", "result": "No position provided"}
        
        # 找到最近的节点
        check = self._check_position(graph, position)
        if "nearest_node" not in check:
            return {"action": "backtrack", "result": "No nearby node found"}
        
        current_node = check["nearest_node"]["node_id"]
        
        try:
            path = nx.shortest_path(graph, current_node, target_node, weight="distance")
            return {
                "action": "backtrack",
                "current_node": current_node,
                "target_node": target_node,
                "path": path,
                "path_length": len(path),
            }
        except nx.NetworkXNoPath:
            return {"action": "backtrack", "result": "No path found"}
    
    def _summary(self, graph) -> Dict:
        """获取图概要"""
        return {
            "action": "summary",
            "num_nodes": graph.number_of_nodes(),
            "num_edges": graph.number_of_edges(),
            "node_descriptions": [
                graph.nodes[n].get("description", "")[:50]
                for n in list(graph.nodes())[:10]
            ],
        }
