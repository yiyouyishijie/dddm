import hashlib
import os
import re
from dataclasses import dataclass
from typing import List, Optional

import requests
import tiktoken
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

TOKENIZER = tiktoken.get_encoding("cl100k_base")


@dataclass
class ChunkConfig:
	chunk_tokens: int = 1000
	overlap_tokens: int = 200


def fetch_and_clean(url: str) -> str:
	# 发送HTTP GET请求获取指定URL的内容，设置20秒超时时间，并添加常见User-Agent
	headers = {
		"User-Agent": (
			os.getenv("HTTP_USER_AGENT")
			or "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
			   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
		)
	}
	resp = requests.get(url, timeout=20, headers=headers)
	resp.raise_for_status()
	soup = BeautifulSoup(resp.text, "html.parser")
	for tag in soup(["script", "style", "nav", "footer", "noscript"]):
		tag.decompose()
	text = soup.get_text("\n")
	text = re.sub(r"\s+", " ", text)
	return text.strip()


def tokenize(text: str) -> List[int]:
	return TOKENIZER.encode(text)


def detokenize(tokens: List[int]) -> str:
	return TOKENIZER.decode(tokens)


def chunk_text(text: str, cfg: ChunkConfig) -> List[str]:
	tokens = tokenize(text)
	chunks: List[str] = []
	i = 0
	while i < len(tokens):
		window = tokens[i: i + cfg.chunk_tokens]
		chunks.append(detokenize(window))
		if i + cfg.chunk_tokens >= len(tokens):
			break
		i += max(1, cfg.chunk_tokens - cfg.overlap_tokens)
	return chunks


def collection_name_from_url(url: str) -> str:
	host = re.sub(r"[^a-zA-Z0-9]+", "-", url.lower())
	return (host[:48] + "-" + hashlib.md5(url.encode()).hexdigest()[:8]).strip("-")


def ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


SYSTEM_RAG_INSTRUCTIONS = (
	"你是一个基于检索增强的助手。严格依据提供的上下文回答问题，"
	"不要臆测。如果上下文不足以回答，请明确说明未在资料中找到。"
)


def get_openai_compatible_client() -> OpenAI:
	api_key = (
		os.getenv("OPENAI_API_KEY")
		or os.getenv("DASHSCOPE_API_KEY")
		or os.getenv("SILICONFLOW_API_KEY")
	)
	base_url = (
		os.getenv("OPENAI_BASE_URL")
		or os.getenv("DASHSCOPE_BASE_URL")
		or None
	)
	if not api_key:
		raise RuntimeError(
			"Missing API key. Set OPENAI_API_KEY or DASHSCOPE_API_KEY (or SILICONFLOW_API_KEY)."
		)
	# 仅当提供了 base_url 时才传入，默认使用 OpenAI 官方
	if base_url:
		return OpenAI(api_key=api_key, base_url=base_url)
	return OpenAI(api_key=api_key)


class OpenAICompatibleEmbedder:
	"""Chroma EmbeddingFunction using OpenAI-compatible API (Qwen/OpenAI)."""

	def __init__(self, model_name: Optional[str] = None) -> None:
		# 默认切换为 OpenAI 嵌入模型
		self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
		self.client = get_openai_compatible_client()

	def __call__(self, input: List[str]) -> List[List[float]]:
		resp = self.client.embeddings.create(model=self.model_name, input=input)
		return [item.embedding for item in resp.data]

	def name(self) -> str:
		return f"openai-compatible:{self.model_name}"

	def embed_documents(self, texts: List[str]) -> List[List[float]]:
		return self(texts)

	def embed_query(self, text: str) -> List[float]:
		return self([text])[0]
