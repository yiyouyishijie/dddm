# 实践题一：RAG Pipeline（网页 -> 知识库 -> 问答）

## 安装
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

## 环境变量
- 必填其一：`OPENAI_API_KEY`（或 `DASHSCOPE_API_KEY`/`SILICONFLOW_API_KEY` 搭配 `OPENAI_BASE_URL`/`DASHSCOPE_BASE_URL`）
- 可选：
  - `OPENAI_BASE_URL`/`DASHSCOPE_BASE_URL`（若不设置，默认走 OpenAI 官方）
  - `EMBEDDING_MODEL`（默认 `text-embedding-3-small`）
  - `CHAT_MODEL`（默认 `gpt-4o-mini`）
  - `HTTP_USER_AGENT` 自定义抓取 UA

## 使用
- 构建索引：
```bash
python -m rag.build_index --url "https://example.com" --collection example
# 指定嵌入模型
python -m rag.build_index --url "https://example.com" --collection example --model text-embedding-3-large
```
- 提问：
```bash
python -m rag.ask --question "这页主要介绍了什么？" --collection example
# 指定通用模型
python -m rag.ask --question "这页主要介绍了什么？" --collection example --model gpt-4o
```

## 切换到 Qwen（可选）
- 设置 `OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`，并提供 `DASHSCOPE_API_KEY`；
- 然后将模型名改为如 `qwen2.5-embedding` 或 `qwen2.5` / `qwen2.5-72b-instruct`。

## 设计说明
- 分割：token 窗口 1000，重叠 200
- 向量库：Chroma，默认使用 OpenAI 嵌入模型
- Prompt：强调严格依据上下文回答，缺证据时明确提示未找到
- 若同名集合先前使用过不同嵌入器，请更换 `--collection` 名或清理持久化目录
