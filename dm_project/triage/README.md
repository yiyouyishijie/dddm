# 实践题二：GitHub Issue 自动分诊 Agent

## 安装
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

## 运行
```bash
python -m triage.main
```

## 设计说明
- 工具：`read_issue_content`、`categorize_issue`、`assign_developer`
- Agent：基于 LangChain ReAct（ZERO_SHOT_REACT_DESCRIPTION），展示思考轨迹与工具调用
- Prompt：对分类标准进行明确约束，要求仅输出三类之一
- 扩展：新增分类时，更新工具分类逻辑与责任人映射即可
