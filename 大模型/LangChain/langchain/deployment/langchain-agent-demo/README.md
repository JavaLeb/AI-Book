# 差旅小助手 · LangChain 前端完整 Demo

一个可以直接跑起来的**生产骨架**：Python 写 Agent，React 写界面，中间用 LangGraph 的流式协议连接。
界面支持流式输出、工具调用卡片、人工审批（Human-in-the-loop）、会话历史、断线重连。

对应文档：[LangChain Frontend Overview (Python)](https://docs.langchain.com/oss/python/langchain/frontend/overview)

---

## 0. 先建立三个认知（新手最容易搞错的地方）

1. **前端不调用大模型。** 前端只跟「Agent Server」说话，Agent Server 才持有模型密钥、执行工具、保存历史。
2. **前端不是「聊天记录渲染器」。** 它拿到的是结构化状态：消息、工具调用、中断、检查点。所以能做审批卡、能改上一条重来、能刷新后继续。
3. **`useStream` 是唯一入口。** 一个 hook 同时给你 `messages`（逐字流）、`toolCalls`（工具状态）、`interrupts`（待审批）、`submit()`（发消息）、`respond()`（批准/拒绝）。

请求链路：

```
浏览器 (localhost:3000)
   │  @langchain/react  useStream()
   ▼
Agent Server (localhost:2024)  ← langgraph dev
   │  create_agent() 编译出的 StateGraph
   ▼
OpenAI / DeepSeek / 任意兼容 OpenAI 协议的模型
```

---

## 1. 用什么工具开发

| 用途 | 工具 | 说明 |
|---|---|---|
| 后端语言 | **Python 3.11+** | 本 demo 用 3.12 |
| 后端依赖管理 | **uv** | 比 pip 快很多；装不上可退回 pip（见 FAQ） |
| Agent 框架 | **langchain 1.x + langgraph 1.x** | `create_agent` 出图，`langgraph dev` 起服务 |
| 后端开发服务器 | **LangGraph CLI**（`langgraph-cli[inmem]`） | 自带热重载、Studio 调试界面、SQLite 持久化 |
| 前端框架 | **Next.js 16 + React 19 + TypeScript** | App Router；也可以用 Vite，本 demo 选 Next 方便一起部署 |
| 前端 Agent 接入 | **`@langchain/react` v1** | 提供 `useStream` |
| 样式 | **Tailwind CSS v4** | 零配置文件，`@import "tailwindcss"` 即可 |
| Markdown 渲染 | **react-markdown + remark-gfm** | 让表格、列表、代码块正常显示 |
| 容器化 | **Docker** | 前端多阶段构建，运行时镜像只带 standalone 产物 |
| 线上部署 | **Vercel**（前端）+ **LangSmith Deployment**（后端） | 也可以全部自托管 |

本文所有代码在以下版本验证过：Node 22.23 / npm 10.9 / Python 3.12 / langchain 1.6.0 / @langchain/react 1.3.1 / Next 16.5.1。

---

## 2. 目录结构

```
langchain-agent-demo/
├── backend/                      # ① Python Agent（不含任何 UI）
│   ├── langgraph.json            #    Agent Server 的入口配置：图在哪里、环境变量文件在哪
│   ├── pyproject.toml            #    Python 依赖（uv / pip 都认）
│   ├── .env.example              #    密钥模板，复制成 .env 后填写
│   └── src/agent/
│       ├── __init__.py
│       ├── graph.py              #    ★ 核心：create_agent + 审批中间件
│       ├── prompts.py            #    系统提示词
│       └── tools.py              #    3 个工具：查天气、搜航班、订机票（模拟数据）
│
├── frontend/                     # ② Next.js 前端
│   ├── next.config.ts            #    standalone 输出，便于 Docker
│   ├── package.json
│   ├── Dockerfile                #    三阶段构建
│   └── src/
│       ├── app/
│       │   ├── layout.tsx        #    HTML 骨架、字体、metadata
│       │   ├── page.tsx          #    ★ 会话管理（localStorage 存历史）
│       │   └── globals.css       #    Tailwind + Markdown 排版
│       ├── components/
│       │   ├── ChatThread.tsx    #    ★ 核心：useStream 在这里被调用
│       │   ├── MessageItem.tsx   #    单条消息（用户气泡 / Markdown 回答 / 工具卡）
│       │   ├── ToolCallCard.tsx  #    工具调用卡片（执行中 / 完成 / 失败）
│       │   ├── ApprovalCard.tsx  #    人工审批卡（批准 / 拒绝 + 理由）
│       │   ├── Composer.tsx      #    输入框（Enter 发送、Shift+Enter 换行）
│       │   ├── Sidebar.tsx       #    侧边栏会话列表
│       │   ├── EmptyState.tsx    #    空状态 + 快捷提问
│       │   └── Markdown.tsx      #    Markdown 渲染器
│       └── lib/
│           └── agent.ts          #    类型定义、消息文本提取、工具名映射
│
├── docker-compose.yml            # ③ 前端镜像编排（后端部署方式见第 6 节）
├── Makefile                      # ④ 常用命令快捷方式
└── README.md
```

**为什么前后端分两个目录？** 它们生命周期不同：前端改样式要频繁发布，后端改 prompt 可能随时回滚。分开后可以独立部署、独立扩缩容，也方便以后把前端交给别人维护。

---

## 3. 从零跑起来（约 15 分钟）

### 3.1 准备

```bash
# 检查版本（低版本会报错）
node -v      # 需要 >= 20.9，推荐 22
python3 -V   # 需要 >= 3.11
uv --version # 没有的话：curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3.2 起后端

```bash
cd backend

# 1) 创建虚拟环境并安装依赖（会自动装 langgraph-cli）
uv sync

# 2) 配置密钥
cp .env.example .env
#    打开 .env，把 OPENAI_API_KEY 填成你自己的

# 3) 启动
uv run langgraph dev --port 2024
```

看到下面这行就成功了：

```
- 🚀 API: http://127.0.0.1:2024
- 🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

**验证后端**（另开一个终端）：

```bash
curl http://127.0.0.1:2024/ok
# {"ok":true}
```

> 没有 OpenAI 账号？`.env` 里改成任意兼容 OpenAI 协议的服务即可：
> ```
> OPENAI_BASE_URL=https://api.deepseek.com/v1
> AGENT_MODEL=openai:deepseek-chat
> OPENAI_API_KEY=sk-你的DeepSeek密钥
> ```
> 智谱、通义、Moonshot、本地 vLLM / Ollama 都是同样改法。

### 3.3 起前端

```bash
cd frontend

npm install

# 告诉前端后端在哪
echo "NEXT_PUBLIC_LANGGRAPH_API_URL=http://127.0.0.1:2024" > .env.local

npm run dev
```

打开 http://localhost:4000 ，点第一条快捷提问，应该能看到文字逐字出现。

### 3.4 验证「人工审批」这条主链路

输入：

```
帮我订 MU1234，乘机人张三
```

预期流程：

1. 出现一张「机票预订 · 执行中」的工具卡；
2. 卡片变成暂停状态，下方弹出黄色「需要你的确认」卡片，列出 `flight_no`、`passenger_name`；
3. 点「批准并执行」→ 后端继续跑 → 出现「预订成功：张三 已出票…」；
4. 点「拒绝…」并填理由 → 助手会收到拒绝原因并改口。

这条链路正是 LangChain 前端相对普通聊天库的核心差异：**图会在工具执行前真正停下来**，前端发一个 `{"decisions":[{"type":"approve"}]}` 才继续，状态存在服务端，刷新页面也不会丢。

---

## 4. 代码导读：只讲你必须看懂的 4 个文件

### 4.1 `backend/src/agent/graph.py`（后端核心，30 行）

```python
graph = create_agent(
    model=_build_model(),                 # openai:gpt-4.1 或任意兼容网关
    tools=TOOLS,                          # 查天气 / 搜航班 / 订机票
    system_prompt=SYSTEM_PROMPT,
    middleware=[
        HumanInTheLoopMiddleware(interrupt_on={"book_flight": True}),
    ],
)
```

三个要点：

- **不传 `checkpointer`。** 用 `langgraph dev` 或 LangSmith 部署时，持久化由 Agent Server 统一接管；自己塞 `SqliteSaver` 会直接报错（这是新手第一大坑，我踩过了）。
- **`interrupt_on={"book_flight": True}`** 是审批的开关：模型一调用这个工具，图就在执行前挂起。
- **`name="travel_agent"`** 只是图的名字，前端用的 `assistantId` 是 `langgraph.json` 里的 key（本 demo 是 `agent`）。

### 4.2 `backend/langgraph.json`（部署清单）

```json
{
  "dependencies": ["."],
  "graphs": { "agent": "./src/agent/graph.py:graph" },
  "env": ".env"
}
```

`graphs` 的 key 就是前端的 `assistantId`。改名字要两边同时改。

### 4.3 `frontend/src/components/ChatThread.tsx`（前端核心）

```tsx
const stream = useStream<AgentState>({
  apiUrl: process.env.NEXT_PUBLIC_LANGGRAPH_API_URL,
  assistantId: "agent",
  threadId: threadId ?? undefined,
  onThreadId,           // 服务端创建会话后回调，用来写进侧边栏
});
```

拿到的 `stream` 上，常用的就 6 个：

| 字段 | 用途 |
|---|---|
| `stream.messages` | 逐字流式的消息数组，直接 map 渲染 |
| `stream.toolCalls` | 所有工具调用（含 status / args / output），用来画卡片 |
| `stream.interrupts` | 挂起的中断，用来画审批卡 |
| `stream.isLoading` | 是否在生成，控制按钮禁用 / 停止按钮 / 光标 |
| `stream.submit({ messages: [...] })` | 发消息 |
| `stream.respond({ decisions: [...] })` | 回答中断（批准 / 拒绝） |

发消息用 `new HumanMessage(text)` 而不是裸对象，是为了让 TypeScript 的类型和 `AgentState` 里的 `BaseMessage[]` 对齐。

### 4.4 `frontend/src/components/ApprovalCard.tsx`（协议细节）

后端 `HumanInTheLoopMiddleware` 抛出的中断长这样：

```json
{
  "action_requests": [
    { "name": "book_flight", "args": { "flight_no": "MU1234", "passenger_name": "张三" } }
  ],
  "review_configs": [{ "action_name": "book_flight", "allowed_decisions": ["approve","edit","reject","respond"] }]
}
```

所以前端从 `interrupt.value`（不是 `payload`）里读 `action_requests`，回复固定格式：

```ts
stream.respond({ decisions: [{ type: "approve" }] });
stream.respond({ decisions: [{ type: "reject", message: "时间不合适" }] });
// 还支持改参数再执行：
stream.respond({ decisions: [{ type: "edit", edited_action: { name: "book_flight", args: {...} } }] });
```

---

## 5. 新手最可能遇到的 6 个错误

| 现象 | 原因 | 解决 |
|---|---|---|
| 页面报「无法连接后端」 | 后端没起 / 端口不对 | `curl http://127.0.0.1:2024/ok` 先确认；检查 `.env.local` |
| 启动后端报 `Port 2024 is already in use` | 上次进程没退干净 | `lsof -ti:2024 \| xargs kill -9`，它会自动换端口，容易看错日志 |
| 启动后端报 `includes a custom checkpointer` | 给 `create_agent` 传了 checkpointer | 删掉，交给 Agent Server |
| 401 / 404 model not found | 模型名或 base_url 不对 | `AGENT_MODEL` 要带 provider 前缀：`openai:gpt-4.1`、`openai:deepseek-chat` |
| 浏览器跨域 `CORS` 报错 | 前端域名不在白名单 | 本地默认 `*`；线上在 `langgraph.json` 加 `"http": {"cors": {"allow_origins": ["https://你的域名"]}}` |
| 改了 `NEXT_PUBLIC_*` 但不生效 | 这个变量在**构建时**写死进 JS | 重新 `npm run build`，Docker 里要用 `--build-arg` |

---

## 6. 部署

### 6.1 后端：两条路

**A. LangSmith Deployment（推荐，省运维）**

1. 把仓库推到 GitHub；
2. 打开 LangSmith 控制台 → Deployments → 新建，仓库指向本项目的 `backend/` 目录；
3. 在环境变量里填 `OPENAI_API_KEY`、`AGENT_MODEL`；
4. 部署完拿到形如 `https://travel-agent-xxxx.us.langgraph.app` 的地址，它就是前端的 `NEXT_PUBLIC_LANGGRAPH_API_URL`。

好处：自动扩缩容、Postgres 持久化、trace 全量记录、Studio 直接看每步执行。

**B. 自托管 Docker**

```bash
cd backend
uv run langgraph build -t travel-agent-api .   # 生成生产镜像
uv run langgraph up --port 8123                # 起 API + Postgres + Redis
```

`langgraph up` 默认带上 Postgres 和 Redis，比 `langgraph dev` 的内存版更接近生产。适合内网部署、数据不出门。

> 注意：自托管镜像里**不要**再用 `.env` 里的开发配置覆盖生产变量，密钥走容器环境变量或 Secret 管理。

### 6.2 前端：Vercel 或 Docker

**Vercel**

1. Import 仓库，Root Directory 选 `frontend`；
2. 环境变量加 `NEXT_PUBLIC_LANGGRAPH_API_URL=https://你的后端地址`；
3. Deploy。改环境变量后必须 Redeploy，因为它参与构建。

**Docker**

```bash
cd frontend
docker build \
  --build-arg NEXT_PUBLIC_LANGGRAPH_API_URL=https://你的后端地址 \
  -t travel-agent-web:latest .

docker run -p 3000:3000 travel-agent-web:latest
```

或用仓库根目录的编排文件：

```bash
NEXT_PUBLIC_LANGGRAPH_API_URL=https://你的后端地址 docker compose up -d --build
```

### 6.3 上线前的生产清单

- [ ] **鉴权**：现在后端是匿名可访问的。生产必须在 `langgraph.json` 配 `auth`（JWT/OAuth），前端用 `defaultHeaders` 带用户 token，而不是把 `apiKey` 塞进浏览器。
- [ ] **限流**：按 user_id 限并发 run，避免一个用户把额度打光。
- [ ] **会话归属**：`thread_id` 要在服务端校验是否属于当前用户，否则改个 id 就能看别人对话。
- [ ] **模型降级**：主模型超时切备用模型，前端通过 `stream.error` 展示可读文案，不要直接抛堆栈。
- [ ] **可观测性**：LangSmith tracing 打开；前端接 Sentry 抓 `stream.error`。
- [ ] **成本**：给 `book_flight` 这类有副作用的工具加幂等键，防止用户连点两次批准扣两次钱。

---

## 7. 这个骨架还能往哪长

- **多会话/多用户**：把 localStorage 换成后端 `client.threads.search()`，登录后拉自己的会话列表。
- **文件上传**：`useStream` 支持多模态消息，配合 `useFiles` 渲染附件。
- **流程可视化**：读 `stream.subgraphs`，把「检索 → 规划 → 执行」画成步骤条。
- **改一条重来**：`useMessageMetadata` + `submit({ forkFrom: checkpointId })`，实现分支对话。
- **换 UI 库**：`useStream` 与组件库解耦，可以直接换 AI Elements、assistant-ui、CopilotKit。

---

## 8. 常用命令速查

```bash
# 后端
cd backend && uv sync                       # 装依赖
cd backend && uv run langgraph dev          # 开发（热重载 + Studio）
cd backend && uv run langgraph build -t x . # 构建生产镜像
cd backend && uv run langgraph up           # 本地生产栈（含 Postgres）

# 前端
cd frontend && npm run dev                  # 开发
cd frontend && npm run build                # 生产构建（预览用 npm run dev 即可）
cd frontend && npx tsc --noEmit             # 只做类型检查
```
