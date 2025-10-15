# 实践题三：非结构化文本到结构化 JSON 提取器

## 安装
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

## 运行
```bash
python -m extractor.main
```

## 设计说明
- 动态 Prompt：根据 Pydantic schema 构建 JSON 生成约束
- 校验与重试：解析失败或校验错误时，将错误信息反馈给 LLM 重生成，最多重试 N 次
- 局限：当文本含糊/矛盾时，LLM 仍可能生成不一致输出；需结合规则或更严格提示
