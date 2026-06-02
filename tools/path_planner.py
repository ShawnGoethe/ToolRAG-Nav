"""
路径规划工具: 基于拓扑图的最短路径规划
"""

import logging
from typing import Dict, List, Optional

from tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class PathPlannerTool(BaseTool):
    """
    路径规划工具
    
    在拓扑图上计算最短路径
    支持 Dijkstra 和 A* 算法
    """
    
    @property
    def name(self) -> str:
        return "path_planner"
    
    @property
    def description(self) -> str:
        return ("Plan a path between two points on the topological map. "
                "Args: graph, source_node, target_node, algorithm. "
                "Returns: path (list of waypoints), total_distance.")
    
    def call(self, graph=None, source_node: int = 0, target_node: int = -1,
             algorithm: str = None, **kwargs) -> Dict:
        """执行路径规划"""
        self._lazy_init()
        
        if graph is None:
            return {"path": [], "total_distance": 0, "summary": "No graph provided"}
        
        algo = algorithm or self.config.algorithm
        
        try:
            import networkx as nx
            
            if not graph.has_node(source_node) or not graph.has_node(target_node):
                return {"path": [], "total_distance": 0, 
                        "summary": f"Source or target node not found"}
            
            if algo == "astar":
                # A* with euclidean heuristic
                def heuristic(u, v):
                    pos_u = graph.nodes[u].get("position", np.zeros(3))
                    pos_v = graph.nodes[v].get("position", np.zeros(3))
                    return float(np.linalg.norm(np.array(pos_u) - np.array(pos_v)))
                
                path = nx.astar_path(graph, source_node, target_node, 
                                    heuristic=heuristic, weight="distance")
            else:
                path = nx.dijkstra_path(graph, source_node, target_node, weight="distance")
            
            total_dist = sum(
                graph.edges[path[i], path[i+1]].get("distance", 0)
                for i in range(len(path) - 1)
            )
            
            return {
                "path": path,
                "total_distance": float(total_dist),
                "num_waypoints": len(path),
                "algorithm": algo,
                "summary": f"Path found: {len(path)} waypoints, {total_dist:.1f}m",
            }
            
        except Exception as e:
            return {"path": [], "total_distance": 0, "summary": f"No path found: {e}"}
