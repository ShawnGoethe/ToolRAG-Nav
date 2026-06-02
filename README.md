# ToolRAG-Nav 实验代码

## 环境准备

```bash
# 1. 基础环境
conda create -n toolrag_nav python=3.10
conda activate toolrag_nav

# 2. 安装依赖
pip install -r requirements.txt

# 3. 安装 Habitat-sim 和 VLN-CE
# 参考: https://github.com/JiangyuangWang/VLN-CE
conda install habitat-sim -c conda-forge -c aihabitat
git clone https://github.com/JiangyuangWang/VLN-CE.git
cd VLN-CE && pip install -e .

# 4. 下载模型权重
# GroundingDINO: https://github.com/IDEA-Research/GroundingDINO
# DepthAnything: https://github.com/DepthAnything/Depth-Anything-V2
# Qwen2.5-VL: 通过API或本地部署
```

## 项目结构

```
code/
├── configs/default.yaml          # 实验配置
├── agents/
│   ├── tool_rag_agent.py         # 核心Agent控制器
│   └── base_agent.py             # 基础Agent
├── knowledge/
│   ├── knowledge_base.py         # 多源知识库
│   ├── adaptive_retriever.py     # 自适应检索
│   ├── topological_memory.py     # 拓扑记忆
│   └── scene_priors.py           # 场景先验知识
├── tools/
│   ├── base_tool.py              # 工具基类
│   ├── visual_grounding.py       # 视觉定位
│   ├── depth_estimation.py       # 深度估计
│   ├── map_builder.py            # 拓扑地图构建
│   ├── path_planner.py           # 路径规划
│   ├── object_detector.py        # 目标检测
│   └── scene_classifier.py       # 场景分类
├── models/
│   └── mllm_controller.py        # MLLM推理接口
├── environment/
│   └── vlnce_env.py              # VLN-CE环境封装
├── evaluation/
│   └── evaluator.py              # 评估指标
├── scripts/
│   ├── run_agent.py              # 主运行脚本
│   ├── build_knowledge_base.py   # 知识库构建
│   └── eval_benchmark.py         # 基准测试
└── utils/
    └── utils.py                  # 工具函数
```

## 运行流程

```bash
# Step 1: 构建知识库（首次运行）
python scripts/build_knowledge_base.py --config configs/default.yaml

# Step 2: 运行Agent
python scripts/run_agent.py --config configs/default.yaml --split val_unseen

# Step 3: 评估
python scripts/eval_benchmark.py --result_dir results/default/
```
