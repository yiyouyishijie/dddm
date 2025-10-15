from typing import Type, Tuple
import json
import os

from pydantic import BaseModel, ValidationError
from openai import OpenAI


def build_json_prompt(text_content: str, output_model: Type[BaseModel]) -> str:
	schema = output_model.model_json_schema()
	return (
		"你是信息抽取助手。根据输入文本，严格输出符合下述 JSON Schema 的对象。\n"
		"只输出合法 JSON，不要添加多余文字。\n\n"
		f"目标 Schema（说明性）：\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
		f"输入文本：\n{text_content}\n\n"
		"现在请输出 JSON："
	)


def try_parse_model(json_text: str, output_model: Type[BaseModel]) -> Tuple[BaseModel | None, str | None]:
	try:
		obj = json.loads(json_text)
		return output_model.model_validate(obj), None
	except (json.JSONDecodeError, ValidationError) as e:
		return None, str(e)


def extract_structured_data(text_content: str, output_model: Type[BaseModel], max_retries: int = 3) -> BaseModel:
	client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
	prompt = build_json_prompt(text_content, output_model)
	error_msg = None
	for attempt in range(max_retries):
		messages = [{"role": "user", "content": prompt}]
		if error_msg:
			messages.append({
				"role": "system",
				"content": f"上次输出不符合 Schema 或解析失败，错误信息：{error_msg}。请仅输出修正后的合法 JSON。"
			})
		resp = client.chat.completions.create(
			model="gpt-4o-mini",
			messages=messages,
			temperature=0,
		)
		text = (resp.choices[0].message.content or "").strip()
		parsed, err = try_parse_model(text, output_model)
		if parsed is not None:
			return parsed
		error_msg = err or "unknown error"
	raise ValueError(f"Failed to extract valid JSON after {max_retries} attempts: {error_msg}")
