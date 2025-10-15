from typing import Dict

from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType, Tool
from langchain.tools import tool
from rich import print

from .tools import read_issue_content, categorize_issue, assign_developer


@tool("read_issue_content", return_direct=False)
def tool_read_issue_content(issue_data: Dict) -> str:
	"""从 Issue JSON 中提取标题与描述正文，并返回纯文本。"""
	return read_issue_content(issue_data)


@tool("categorize_issue", return_direct=False)
def tool_categorize_issue(text_content: str) -> str:
	"""将文本内容分类为三选一：Bug / Feature Request / Question。仅返回三者之一。"""
	return categorize_issue(text_content)


@tool("assign_developer", return_direct=False)
def tool_assign_developer(category: str) -> str:
	"""根据分类为 Issue 指派负责人，返回负责人姓名。"""
	return assign_developer(category)


def build_agent(verbose: bool = True):
	llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
	tools = [
		Tool.from_function(tool_read_issue_content),
		Tool.from_function(tool_categorize_issue),
		Tool.from_function(tool_assign_developer),
	]
	agent = initialize_agent(
		tools=tools,
		llm=llm,
		agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
		verbose=verbose,
	)
	return agent


def run_triage(issue_json: Dict) -> Dict:
	agent = build_agent(verbose=True)
	question = (
		"你是一个Issue自动分诊Agent。目标：读取给定的Issue JSON，"
		"调用合适的工具获得文本，进行分类，并给出分配的负责人。"
		"请输出最终的分类和负责人姓名。"
	)
	result_text = agent.run({"input": question, "issue_data": issue_json})
	print(f"[bold cyan]Agent Final:[/] {result_text}")
	category = None
	assignee = None
	for label in ["Bug", "Feature Request", "Question"]:
		if label in result_text:
			category = label
			break
	if "张三" in result_text:
		assignee = "张三"
	elif "李四" in result_text:
		assignee = "李四"
	elif "王五" in result_text:
		assignee = "王五"
	return {"category": category, "assignee": assignee, "raw": result_text}
