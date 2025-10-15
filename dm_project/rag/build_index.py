import argparse
import os
from typing import List

import chromadb
from rich import print

try:
	from .utils import (
		ChunkConfig,
		chunk_text,
		collection_name_from_url,
		ensure_dir,
		fetch_and_clean,
		OpenAICompatibleEmbedder,
	)
except ImportError:
	from utils import (
		ChunkConfig,
		chunk_text,
		collection_name_from_url,
		ensure_dir,
		fetch_and_clean,
		OpenAICompatibleEmbedder,
	)

DEFAULT_PERSIST_DIR = os.path.join("rag_store")


def build_index(url: str, collection: str | None, persist_dir: str = DEFAULT_PERSIST_DIR,
				model: str = "text-embedding-3-small") -> str:
	ensure_dir(persist_dir)
	collection_name = collection or collection_name_from_url(url)
	client = chromadb.PersistentClient(path=persist_dir)

	embedder = OpenAICompatibleEmbedder(model_name=model)
	coll = client.get_or_create_collection(collection_name, embedding_function=embedder)

	print(f"[bold cyan]Fetching[/] {url} ...")
	text = fetch_and_clean(url)

	print("[bold cyan]Chunking[/] text ...")
	chunks = chunk_text(text, ChunkConfig())
	if not chunks:
		raise RuntimeError("No content extracted from URL")

	print(f"Adding {len(chunks)} chunks into collection: [bold]{collection_name}[/]")
	ids: List[str] = []
	metadatas = []
	for i, chunk in enumerate(chunks):
		ids.append(f"{collection_name}-{i}")
		metadatas.append({"url": url, "chunk_index": i})

	coll.add(ids=ids, documents=chunks, metadatas=metadatas)
	print("[green]Done.[/]")
	return collection_name


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Build a Chroma index from a web page")
	parser.add_argument("--url", required=True, help="Target URL")
	parser.add_argument("--collection", required=False, help="Collection name (optional)")
	parser.add_argument("--persist-dir", default=DEFAULT_PERSIST_DIR, help="Chroma persist dir")
	parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"), help="Embedding model name")
	args = parser.parse_args()

	name = build_index(args.url, args.collection, args.persist_dir, args.model)
	print(f"Collection ready: [bold]{name}[/]")
