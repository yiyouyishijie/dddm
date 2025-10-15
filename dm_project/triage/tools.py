from typing import Dict

from openai import OpenAI
import os

CATEGORY_TO_OWNER = {
	"Bug": "张三",
	"Feature Request": "李四",
	"Question": "王五",
}


def read_issue_content(issue_data: Dict) -> str:
	"""
	Extract title and body from an issue-like JSON. Returns a clean text block.
	
	Expected keys: {"title": str, "body": str}
	"""
	title = (issue_data or {}).get("title", "").strip()
	body = (issue_data or {}).get("body", "").strip()
	return f"Title: {title}\nBody: {body}"


def categorize_issue(text_content: str) -> str:
	"""
	Use an LLM to categorize the issue content into one of:
	- Bug
	- Feature Request
	- Question
	
	Returns the category string exactly as one of the three.
	"""
	prompt = (
		"你是一名资深开源项目维护者。请阅读如下 Issue 文本，并从以下三类中选择最合适的一类：\n"
		"1) Bug：明确描述了错误、异常、崩溃、回归等问题\n"
		"2) Feature Request：提出新功能、改进建议或增强需求\n"
		"3) Question：一般性咨询、使用方法、环境配置等问题\n\n"
		"仅输出以下之一：Bug / Feature Request / Question。\n\n"
		f"Issue 文本：\n{text_content}"
	)
	client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
	resp = client.chat.completions.create(
		model="gpt-4o-mini",
		messages=[{"role": "user", "content": prompt}],
		temperature=0,
	)
	category = (resp.choices[0].message.content or "").strip()
	if category not in CATEGORY_TO_OWNER:
		low = text_content.lower()
		if any(k in low for k in ["bug", "error", "crash", "exception"]):
			return "Bug"
		if any(k in low for k in ["feature", "enhancement", "improve"]):
			return "Feature Request"
		return "Question"
	return category


def assign_developer(category: str) -> str:
	"""
	Assign an owner name given the category. Falls back to a default.
	"""
	return CATEGORY_TO_OWNER.get(category, "未指定")
