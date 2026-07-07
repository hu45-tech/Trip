# Trip Planner

Trip Planner 是一个面向真实旅行规划场景的智能行程系统。它不是单轮 prompt 生成文本，而是把 LangGraph 多 Agent 编排、地图与 POI 工具、规则排程、RAG 记忆、质量评估、版本化保存和现代前端体验串成一条可验证的产品链路，输出可展示、可编辑、可保存的多日行程。

## 当前定位

- 面向用户：输入目的地、日期、人数、预算、交通/住宿偏好、每日景点上限和自由需求，获得结构化旅行计划。
- 面向工程：用 Actorized LangGraph 拆分“收集证据、路线取舍、时间线排程、质量修复”等职责，降低单个大 prompt 的不可控性。
- 面向产品：先用 Plan Preview 校准方向，再触发真实工具查询和完整生成；生成后支持编辑、重排、版本保存与偏好沉淀。

## 核心能力

- Actorized LangGraph：`Memory Curator -> Travel Orchestrator -> Info Scout -> Route Strategist -> Hybrid Scheduler -> Quality Critic`。
- Plan Preview：完整生成前先生成轻量草案，让用户确认每日方向、假设、风险和修订意见。
- 真实证据收集：景点、天气、酒店、餐厅、本地活动、交通估时通过工具统一归一为 `EvidenceFact`。
- 约束感知规划：支持出行人数、每日景点上限、预算、时间窗口、交通方式、住宿偏好和自由文本约束。
- 餐饮与预算联动：餐厅工具按人数估算费用，预算汇总区分景点、餐饮、酒店、交通。
- 节奏感排程：Hybrid Scheduler 在确定性时间线基础上补充家庭/轻松/夜间活动等节奏判断。
- 质量闭环：Quality Critic 合并结构校验、LLM-as-Judge、局部修复和必要重排。
- 记忆增强：从历史请求、Plan Preview 反馈、编辑行为和路线经验中抽取可检索记忆，并由 Memory Curator 先裁决再注入。
- 前端画报风：首页、预览页和结果页采用 Editorial Luxury & Glassmorphism 风格，使用电影感背景、暖玻璃卡片、深苔绿/燕麦白/陶土色调。

## 技术栈

### 后端

- Python / FastAPI
- LangGraph / LangChain / OpenAI-compatible LLM API
- SQLAlchemy / PostgreSQL / pgvector
- Pydantic / pydantic-settings
- 高德地图服务、PredictHQ、本地 embedding、LangSmith 可观测性

### 前端

- Vue 3 / TypeScript / Vite
- Ant Design Vue / Axios
- 高德地图 JavaScript API
- html2canvas / jsPDF

## 项目结构

```text
trip-planner/
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   │   ├── memory_curator/
│   │   │   ├── travel_orchestrator/
│   │   │   ├── info_scout/
│   │   │   ├── route_strategist/
│   │   │   ├── hybrid_scheduler/
│   │   │   ├── quality_critic/
│   │   │   └── tools/
│   │   │       ├── attractions_tool.py
│   │   │       ├── weather_tool.py
│   │   │       ├── hotels_tool.py
│   │   │       ├── restaurants_tool.py
│   │   │       ├── local_events_tool.py
│   │   │       └── transit_tool.py
│   │   ├── api/
│   │   ├── db/
│   │   ├── graph/
│   │   ├── models/
│   │   ├── repositories/
│   │   ├── services/
│   │   └── config.py
│   └── test_*.py
├── frontend/
│   └── src/
│       ├── assets/
│       ├── services/
│       ├── styles/
│       ├── types/
│       └── views/
├── docs/
└── README.md
```

## LangGraph 主流程

```mermaid
flowchart TD
    A([Start]) --> M[Memory Curator]
    M --> O[Travel Orchestrator]
    O -->|证据不足| I[Info Scout]
    I --> O
    O -->|证据齐备| R[Route Strategist]
    R --> O
    O -->|需要排程| S[Hybrid Scheduler]
    S --> Q[Quality Critic]
    Q -->|需要重排| S
    Q -->|通过| E([END])
```

这条链路的关键点是：LLM 不直接“一步到位”写最终行程，而是先收集证据，再做路线语义决策，然后由确定性排程器落时间线，最后用质量节点检查和修复。

## 工具注册

统一入口位于 `backend/app/agents/tools/__init__.py`：

```python
CAPABILITY_TOOLS = {
    "estimate_transit_time_tool": estimate_transit_time_tool,
    "query_weather_tool": query_weather_tool,
    "search_attractions_tool": search_attractions_tool,
    "search_hotels_tool": search_hotels_tool,
    "search_local_events_tool": search_local_events_tool,
    "search_restaurants_tool": search_restaurants_tool,
}
```

新增工具建议保持现有模式：用 Pydantic 定义输入 schema，用 `@tool(args_schema=...)` 封装能力，只调用 service 或外部 API，不直接读写 graph state；再在工具注册表、Actor adapter、prompt 消费规则和测试里同步接入。

## 前端体验示意

```text
+--------------------------------------------------------------------------------+
| cinematic coastline / mountain background                                      |
|  M MODERN JOURNEY                                      backend status / export  |
|                                                                                |
|        智能旅行规划助手                                                        |
|        Trip Planner · Plan Preview · 2026                                      |
|                                                                                |
| +-------------------------- warm glass planner card -------------------------+  |
| | 01  城市 / 日期 / 人数 / 预算                                               |  |
| | 02  交通方式 / 住宿偏好 / 每日景点上限                                     |  |
| | 03  自由需求 + AI 预览按钮                                                  |  |
| +---------------------------------------------------------------------------+  |
+--------------------------------------------------------------------------------+
```

结果页延续同一套画报风格：左侧为半透明导航，中间展示预算、天气、风险和每日时间线，右侧结合地图与景点/餐饮/酒店证据展示。

## 配置

后端环境变量主要包括：

```env
LLM_API_KEY=your_llm_api_key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen3.5-plus
JUDGE_MODEL=glm-4.7
AMAP_API_KEY=your_amap_key
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/trip_planner

# Agent toggles
MEMORY_CURATOR_USE_LLM=true
TRAVEL_ORCHESTRATOR_USE_LLM=true
INFO_SCOUT_USE_LLM=true
ROUTE_STRATEGIST_USE_LLM=true

# RAG / embeddings
EMBEDDING_PROVIDER=ollama
EMBEDDING_BASE_URL=http://localhost:11435
LLM_EMBEDDING_MODEL=bge-m3
EMBEDDING_DIMENSIONS=1024
RAG_DEBUG=false

# Optional integrations
PREDICTHQ_API_KEY=your_predicthq_key
UNSPLASH_ACCESS_KEY=your_unsplash_key
ENABLE_LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=trip-planner
# LANGSMITH_ENDPOINT=https://api.smith.langchain.com
# LANGSMITH_WORKSPACE_ID=00000000-0000-0000-0000-000000000000
```

LangSmith tracing 是可选能力。启用后，LangChain/LangGraph run 会归档到 `trip-planner` project，Actor span 只记录摘要元数据，避免直接暴露完整 graph state。多 workspace 账号可填写 `LANGSMITH_WORKSPACE_ID`，该值必须是 workspace UUID，不是项目名。

## 快速启动

### 后端

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

也可以直接运行：

```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

API 文档地址：`http://localhost:8000/docs`

### 前端

```bash
cd frontend
npm install
npm run dev
```

默认访问：`http://localhost:5173`

## 常用验证

```bash
pytest -q backend/test_phase1_info_gathering.py
pytest -q backend/test_multi_agent_actor_remap.py
pytest -q backend/test_phase3_transit_filtering.py
cd frontend
npm run build
```

## 关键文档

- `docs/完整项目介绍.md`：完整项目背景、架构、Agent 分工、RAG、前端交互和工程亮点。
- `backend/visualize_workflow.py`：输出当前 LangGraph 工作流示意。
- `backend/test_*.py`：后端关键回归测试。
