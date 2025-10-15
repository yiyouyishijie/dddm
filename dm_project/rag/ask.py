import argparse
import os
from typing import List

import chromadb
from rich import print

try:
	from .utils import SYSTEM_RAG_INSTRUCTIONS, get_openai_compatible_client
except ImportError:
	from utils import SYSTEM_RAG_INSTRUCTIONS, get_openai_compatible_client


DEFAULT_PERSIST_DIR = os.path.join("rag_store")


def answer_question(question: str, collection: str, persist_dir: str = DEFAULT_PERSIST_DIR,
					model: str = "gpt-4o-mini", k: int = 4) -> str:
	client = chromadb.PersistentClient(path=persist_dir)
	coll = client.get_collection(collection)

	results = coll.query(query_texts=[question], n_results=k)
	docs: List[str] = results.get("documents", [[]])[0]
	metas: List[dict] = results.get("metadatas", [[]])[0]

	context_parts = []
	for idx, (doc, meta) in enumerate(zip(docs, metas)):
		context_parts.append(f"[Chunk {idx}] URL={meta.get('url')} IDX={meta.get('chunk_index')}\n{doc}")
	context = "\n\n".join(context_parts)

	prompt = (
		f"系统指令：{SYSTEM_RAG_INSTRUCTIONS}\n\n"
		f"用户问题：{question}\n\n"
		f"以下是已检索到的资料片段，请严格基于这些内容回答：\n{context}\n\n"
		"回答要求：\n- 优先引用证据片段，必要时给出页面上下文总结\n- 若无足够证据，请回答：未在资料中找到\n"
	)

	llm = get_openai_compatible_client()
	resp = llm.chat.completions.create(
		model=model,
		messages=[
			{"role": "system", "content": SYSTEM_RAG_INSTRUCTIONS},
			{"role": "user", "content": prompt},
		],
		temperature=0.2,
	)
	return resp.choices[0].message.content or ""


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Ask a question against a Chroma RAG index")
	parser.add_argument("--question", required=True, help="User question")
	parser.add_argument("--collection", required=True, help="Collection name")
	parser.add_argument("--persist-dir", default=DEFAULT_PERSIST_DIR, help="Chroma persist dir")
	parser.add_argument("--model", default=os.getenv("CHAT_MODEL", "gpt-4o-mini"), help="LLM model name")
	parser.add_argument("--k", type=int, default=4, help="Top-k chunks to retrieve")
	args = parser.parse_args()

	ans = answer_question(args.question, args.collection, args.persist_dir, args.model, args.k)
	print(f"[bold green]{ans}[/]")
