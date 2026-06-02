"""
ToolRAG-Nav: Tool-Augmented RAG Agent for Vision-Language Navigation
主Agent控制器 - 实现完整的 Observe→Retrieve→Reason→Execute→Act→Reflect 循环
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np
from omegaconf import OmegaConf

from knowledge.knowledge_base import MultiSourceKnowledgeBase
from knowledge.adaptive_retriever import AdaptiveRetriever
from models.mllm_controller import MLLMController
from tools import ToolRegistry
from environment.vlnce_env import VLNCEEnvironment
from evaluation.evaluator import VLNEvaluator

logger = logging.getLogger(__name__)


@dataclass
class NavigationState:
    """Agent在每一步的完整状态"""
    step: int = 0
    instruction: str = ""
    current_observation: Optional[Dict] = None
    action_history: List[str] = field(default_factory=list)
    retrieved_knowledge: Optional[Dict] = None
    tool_results: Optional[Dict] = None
    difficulty: float = 0.0
    confidence: float = 1.0
    stuck_count: int = 0
    reflection_count: int = 0
    trajectory: List[Dict] = field(default_factory=list)
    topological_graph: Optional[Any] = None


class ToolRAGNavAgent:
    """
    ToolRAG-Nav 主Agent类
    
    导航循环: Observe → Retrieve → Reason & Plan → Execute Tools → Act → Reflect
    """
    
    def __init__(self, config: OmegaConf):
        self.config = config
        self.max_steps = config.env.max_steps
        
        # 初始化MLLM控制器
        self.controller = MLLMController(config.mllm)
        
        # 初始化知识库和检索器
        self.knowledge_base = MultiSourceKnowledgeBase(config.knowledge)
        self.retriever = AdaptiveRetriever(config.retrieval, self.knowledge_base)
        
        # 初始化工具注册表
        self.tool_registry = ToolRegistry(config.tools)
        
        # 自反思参数
        self.reflection_enabled = config.reflection.enabled
        self.stuck_threshold = config.reflection.stuck_steps
        self.min_confidence = config.reflection.min_confidence
        self.max_reflections = config.reflection.max_reflections
        
        # Agent动作空间
        self.action_map = {
            "move_forward": 0,
            "turn_left": 1,
            "turn_right": 2,
            "look_up": 3,
            "look_down": 4,
            "stop": 5,
        }
        
        logger.info("ToolRAG-Nav Agent initialized successfully")
        logger.info(f"  Tools: {list(self.tool_registry.tools.keys())}")
        logger.info(f"  Knowledge sources: {self.knowledge_base.active_sources()}")
    
    def reset(self, instruction: str, env: VLNCEEnvironment) -> NavigationState:
        """重置Agent状态，开始新的导航episode"""
        state = NavigationState(
            instruction=instruction,
            topological_graph=self.knowledge_base.topological_memory.init_graph(),
        )
        
        # 初始观察
        obs = env.get_observation()
        state.current_observation = obs
        
        # 初始场景分类
        if self.tool_registry.is_available("scene_classifier"):
            scene_result = self.tool_registry.call("scene_classifier", obs["rgb"])
            state.current_observation["scene_type"] = scene_result.get("scene_type", "unknown")
        
        logger.info(f"Episode started. Instruction: {instruction[:80]}...")
        return state
    
    def step(self, state: NavigationState, env: VLNCEEnvironment) -> NavigationState:
        """执行一个完整的导航步骤"""
        state.step += 1
        
        # 1. Observe - 获取当前观察
        obs = env.get_observation()
        state.current_observation = obs
        
        # 2. Retrieve - 自适应检索
        state = self._retrieve(state)
        
        # 3. Reason & Plan - MLLM推理与规划
        reasoning_result = self._reason_and_plan(state)
        state.confidence = reasoning_result.get("confidence", 0.5)
        
        # 4. Execute Tools - 工具调用
        if reasoning_result.get("tool_calls"):
            state = self._execute_tools(state, reasoning_result["tool_calls"])
        
        # 5. Act - 执行动作
        action = reasoning_result.get("action", "stop")
        state.action_history.append(action)
        env.step(self.action_map.get(action, 5))
        
        # 更新拓扑地图
        self._update_topological_memory(state, env)
        
        # 检测是否stuck
        state = self._check_stuck(state)
        
        # 6. Reflect - 自我反思
        if self.reflection_enabled and self._should_reflect(state):
            state = self._reflect(state, env)
        
        # 记录轨迹
        state.trajectory.append({
            "step": state.step,
            "observation": obs.get("description", ""),
            "retrieved": state.retrieved_knowledge,
            "tool_results": state.tool_results,
            "reasoning": reasoning_result.get("reasoning", ""),
            "action": action,
            "confidence": state.confidence,
            "difficulty": state.difficulty,
        })
        
        return state
    
    def navigate(self, env: VLNCEEnvironment, instruction: str) -> NavigationState:
        """执行完整的导航episode"""
        state = self.reset(instruction, env)
        
        for step in range(self.max_steps):
            state = self.step(state, env)
            
            if state.action_history and state.action_history[-1] == "stop":
                logger.info(f"Agent stopped at step {state.step}")
                break
        
        logger.info(
            f"Episode finished. Steps: {state.step}, "
            f"Actions: {len(state.action_history)}, "
            f"Reflections: {state.reflection_count}"
        )
        return state
    
    # ==================== 内部方法 ====================
    
    def _retrieve(self, state: NavigationState) -> NavigationState:
        """自适应检索相关知识"""
        # 构建检索查询
        query = self._build_retrieval_query(state)
        
        # 估算导航难度
        state.difficulty = self.retriever.estimate_difficulty(
            remaining_length=self._estimate_remaining_length(state),
            confidence=state.confidence,
            stuck_count=state.stuck_count,
        )
        
        # 根据难度决定检索粒度
        retrieval_results = self.retriever.retrieve(
            query=query,
            difficulty=state.difficulty,
            instruction=state.instruction,
        )
        
        state.retrieved_knowledge = retrieval_results
        return state
    
    def _reason_and_plan(self, state: NavigationState) -> Dict:
        """MLLM推理与规划"""
        # 构建prompt
        prompt = self._build_agent_prompt(state)
        
        # 调用MLLM
        response = self.controller.generate(prompt, image=state.current_observation.get("rgb"))
        
        # 解析响应
        result = self._parse_agent_response(response)
        
        return result
    
    def _execute_tools(self, state: NavigationState, tool_calls: List[Dict]) -> NavigationState:
        """执行工具调用"""
        tool_results = {}
        
        for call in tool_calls:
            tool_name = call.get("name", "")
            tool_args = call.get("args", {})
            
            if self.tool_registry.is_available(tool_name):
                try:
                    # 合并当前观察到工具参数
                    if "image" not in tool_args and state.current_observation.get("rgb") is not None:
                        tool_args["image"] = state.current_observation["rgb"]
                    
                    result = self.tool_registry.call(tool_name, **tool_args)
                    tool_results[tool_name] = result
                    logger.debug(f"Tool [{tool_name}] executed: {str(result)[:100]}")
                except Exception as e:
                    tool_results[tool_name] = {"error": str(e)}
                    logger.warning(f"Tool [{tool_name}] failed: {e}")
            else:
                tool_results[tool_name] = {"error": f"Tool {tool_name} not available"}
                logger.warning(f"Tool [{tool_name}] not available")
        
        state.tool_results = tool_results
        return state
    
    def _reflect(self, state: NavigationState, env: VLNCEEnvironment) -> NavigationState:
        """自我反思机制"""
        state.reflection_count += 1
        
        if state.reflection_count > self.max_reflections:
            logger.info("Max reflections reached, skipping")
            return state
        
        logger.info(f"Self-reflection triggered (count={state.reflection_count})")
        
        # 构建反思prompt
        reflection_prompt = self._build_reflection_prompt(state)
        
        # 调用MLLM进行反思
        reflection_result = self.controller.generate(reflection_prompt)
        
        # 解析反思结果
        parsed = self._parse_agent_response(reflection_result)
        
        # 反思可能触发：重新检索 + 工具调用
        if self.config.reflection.re_retrieve:
            # 扩展查询重新检索
            expanded_query = parsed.get("expanded_query", "")
            if expanded_query:
                state.retrieved_knowledge = self.retriever.retrieve(
                    query=expanded_query,
                    difficulty=1.0,  # 反思时使用细粒度检索
                    instruction=state.instruction,
                )
        
        # 执行反思触发的工具调用
        if parsed.get("tool_calls"):
            state = self._execute_tools(state, parsed["tool_calls"])
        
        # 使用地图工具检查当前位置
        if self.tool_registry.is_available("map_builder"):
            map_result = self.tool_registry.call("map_builder", 
                graph=state.topological_graph,
                action="check_position",
                current_pos=env.get_agent_state())
            state.tool_results["map_check"] = map_result
        
        # 使用深度估计检查可通行性
        if self.tool_registry.is_available("depth_estimation"):
            depth_result = self.tool_registry.call("depth_estimation", 
                image=state.current_observation["rgb"])
            state.tool_results["depth_check"] = depth_result
        
        # 重置stuck计数
        state.stuck_count = 0
        
        return state
    
    def _check_stuck(self, state: NavigationState) -> NavigationState:
        """检测Agent是否stuck"""
        if len(state.action_history) < 3:
            return state
        
        # 检查最近几步是否有实质性进展
        recent_actions = state.action_history[-3:]
        
        # 如果连续转向 (left-right-left 模式)
        if len(recent_actions) >= 3:
            if recent_actions.count("turn_left") >= 2 and recent_actions.count("turn_right") >= 1:
                state.stuck_count += 1
            elif recent_actions.count("turn_right") >= 2 and recent_actions.count("turn_left") >= 1:
                state.stuck_count += 1
        
        # 如果置信度持续很低
        if state.confidence < self.min_confidence:
            state.stuck_count += 1
        
        return state
    
    def _should_reflect(self, state: NavigationState) -> bool:
        """判断是否需要触发反思"""
        return (
            state.stuck_count >= self.stuck_threshold or
            state.confidence < self.min_confidence
        ) and state.reflection_count < self.max_reflections
    
    def _build_retrieval_query(self, state: NavigationState) -> str:
        """构建检索查询"""
        obs_desc = state.current_observation.get("description", "")
        scene_type = state.current_observation.get("scene_type", "unknown")
        
        # 近期动作摘要
        recent_actions = state.action_history[-5:] if state.action_history else []
        action_summary = " → ".join(recent_actions) if recent_actions else "None"
        
        query = (
            f"Instruction: {state.instruction}\n"
            f"Current scene: {scene_type}\n"
            f"Current observation: {obs_desc}\n"
            f"Recent actions: {action_summary}"
        )
        return query
    
    def _build_agent_prompt(self, state: NavigationState) -> str:
        """构建Agent的MLLM输入prompt"""
        # 可用工具列表
        available_tools = self.tool_registry.get_descriptions()
        
        # 检索到的知识
        knowledge_text = self._format_retrieved_knowledge(state.retrieved_knowledge)
        
        # 工具执行结果
        tool_text = self._format_tool_results(state.tool_results)
        
        # 动作历史
        action_history = " → ".join(state.action_history[-10:]) if state.action_history else "None"
        
        prompt = f"""You are a navigation agent following a natural language instruction to reach a target location in a 3D indoor environment.

[Instruction]: {state.instruction}

[Current Scene]: {state.current_observation.get('scene_type', 'unknown')}

[Retrieved Knowledge]:
{knowledge_text}

[Tool Execution Results]:
{tool_text}

[Available Tools]:
{available_tools}

[Navigation History]: {action_history}
[Current Step]: {state.step}/{self.max_steps}
[Difficulty Level]: {state.difficulty:.2f}

[Task]:
1. Analyze the current situation based on the observation, retrieved knowledge, and tool results.
2. Decide whether you need to call any tools (e.g., to detect objects, estimate depth, or check the map).
3. Output your reasoning, optional tool calls, and the next navigation action.

[Output Format]:
Reasoning: <your step-by-step analysis>
Confidence: <0.0-1.0>
Tool Calls: <Tool[name](args) or None>
Action: <move_forward|turn_left|turn_right|look_up|look_down|stop>"""
        
        return prompt
    
    def _build_reflection_prompt(self, state: NavigationState) -> str:
        """构建反思prompt"""
        recent_trajectory = state.trajectory[-5:] if state.trajectory else []
        traj_text = "\n".join([
            f"  Step {t['step']}: action={t['action']}, confidence={t['confidence']:.2f}"
            for t in recent_trajectory
        ])
        
        prompt = f"""You are stuck during navigation. Analyze why and propose a corrective plan.

[Instruction]: {state.instruction}
[Current Scene]: {state.current_observation.get('scene_type', 'unknown')}
[Recent Trajectory]:
{traj_text}
[Stuck Count]: {state.stuck_count}
[Reflection #: {state.reflection_count}]

[Task]:
1. Diagnose why you are stuck (e.g., wrong room, missed landmark, obstacle).
2. Propose an expanded search query to retrieve more relevant knowledge.
3. Decide if any tools should be called to verify your diagnosis.
4. Output a corrective action plan.

[Output Format]:
Diagnosis: <why you are stuck>
Expanded Query: <new retrieval query>
Tool Calls: <Tool[name](args) or None>
Corrective Plan: <step-by-step plan>"""
        
        return prompt
    
    def _parse_agent_response(self, response: str) -> Dict:
        """解析MLLM响应"""
        result = {
            "reasoning": "",
            "confidence": 0.5,
            "tool_calls": [],
            "action": "stop",
        }
        
        lines = response.strip().split("\n")
        
        for line in lines:
            line = line.strip()
            
            if line.startswith("Reasoning:"):
                result["reasoning"] = line.replace("Reasoning:", "").strip()
            
            elif line.startswith("Confidence:"):
                try:
                    result["confidence"] = float(line.replace("Confidence:", "").strip())
                except ValueError:
                    result["confidence"] = 0.5
            
            elif line.startswith("Tool Calls:"):
                tool_text = line.replace("Tool Calls:", "").strip()
                if tool_text.lower() not in ("none", "n/a", ""):
                    result["tool_calls"] = self._parse_tool_calls(tool_text)
            
            elif line.startswith("Action:"):
                action = line.replace("Action:", "").strip().lower()
                if action in self.action_map:
                    result["action"] = action
        
        # 如果有多行reasoning，拼接
        reasoning_lines = []
        capture_reasoning = False
        for line in lines:
            if line.strip().startswith("Reasoning:"):
                capture_reasoning = True
                reasoning_lines.append(line.strip().replace("Reasoning:", "").strip())
            elif capture_reasoning:
                if line.strip().startswith(("Confidence:", "Tool Calls:", "Action:")):
                    capture_reasoning = False
                else:
                    reasoning_lines.append(line.strip())
        if reasoning_lines:
            result["reasoning"] = " ".join(reasoning_lines)
        
        return result
    
    def _parse_tool_calls(self, tool_text: str) -> List[Dict]:
        """解析工具调用文本，格式: Tool[name](args)"""
        import re
        calls = []
        
        # 匹配 Tool[tool_name](arg1=val1, arg2=val2)
        pattern = r'Tool\[(\w+)\]\(([^)]*)\)'
        matches = re.findall(pattern, tool_text)
        
        for tool_name, args_str in matches:
            args = {}
            if args_str.strip():
                for arg_pair in args_str.split(","):
                    if "=" in arg_pair:
                        key, val = arg_pair.split("=", 1)
                        args[key.strip()] = val.strip().strip('"\'')
            calls.append({"name": tool_name, "args": args})
        
        return calls
    
    def _format_retrieved_knowledge(self, knowledge: Optional[Dict]) -> str:
        """格式化检索到的知识"""
        if not knowledge:
            return "No knowledge retrieved."
        
        parts = []
        
        if "scene_prior" in knowledge and knowledge["scene_prior"]:
            parts.append("Scene Prior: " + knowledge["scene_prior"])
        
        if "experience" in knowledge and knowledge["experience"]:
            for i, exp in enumerate(knowledge["experience"][:3]):
                parts.append(f"Experience {i+1}: {exp.get('summary', str(exp)[:200])}")
        
        if "topological" in knowledge and knowledge["topological"]:
            parts.append("Topological Info: " + knowledge["topological"])
        
        return "\n".join(parts) if parts else "No relevant knowledge found."
    
    def _format_tool_results(self, results: Optional[Dict]) -> str:
        """格式化工具执行结果"""
        if not results:
            return "No tool results."
        
        parts = []
        for tool_name, result in results.items():
            if isinstance(result, dict) and "error" in result:
                parts.append(f"[{tool_name}] Error: {result['error']}")
            else:
                parts.append(f"[{tool_name}] {str(result)[:300]}")
        
        return "\n".join(parts)
    
    def _estimate_remaining_length(self, state: NavigationState) -> float:
        """估算剩余路径长度（归一化到0-1）"""
        # 简单启发式：根据已走步数和指令长度估算
        instruction_words = len(state.instruction.split())
        steps_taken = state.step
        estimated_total = instruction_words * 3  # 粗略估计
        remaining = max(0, estimated_total - steps_taken)
        return min(1.0, remaining / max(1, estimated_total))
    
    def _update_topological_memory(self, state: NavigationState, env: VLNCEEnvironment) -> None:
        """更新拓扑记忆"""
        if self.knowledge_base.topological_memory is None:
            return
        
        agent_state = env.get_agent_state()
        self.knowledge_base.topological_memory.add_observation(
            position=agent_state["position"],
            rotation=agent_state["rotation"],
            observation=state.current_observation,
            step=state.step,
        )
        state.topological_graph = self.knowledge_base.topological_memory.graph
