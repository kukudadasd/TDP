import os
from concurrent.futures import ThreadPoolExecutor
from hipporag.HippoRAG import HippoRAG
import json
import argparse
from typing import Any, List, Tuple
os.environ.setdefault("OPENAI_API_KEY", os.getenv("LLM_API_KEY", "your_api_key"))
DEFAULT_INPUT_JSON = "your_input_path"
DEFAULT_OUTPUT_JSON = "your_output_path"
DEFAULT_TOP_K = your_top_k
SAVE_DIR = "your_working_dir"
LLM_MODEL_NAME = "your_llm_model_name"
EMBEDDING_MODEL_NAME = "your_embedding_model_name"

def load_json(path: str) -> Any:
    if not os.path.exists(path):
        raise FileNotFoundError(f"file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def join_sentences_with_space(sentences: Any) -> str:
    if sentences is None:
        return ""
    if isinstance(sentences, str):
        parts = [sentences.strip()]
    elif isinstance(sentences, list):
        parts = []
        for s in sentences:
            ss = str(s).strip()
            if ss:
                parts.append(ss)
    else:
        parts = []
    return " ".join(parts)
def retrieve_docs_and_triples(
    hipporag: HippoRAG,
    query: str,
    top_k: int,
) -> Tuple[List[str], List[Any]]:
    query = (query or "").strip()
    if not query:
        return [], []
    results = hipporag.retrieve(queries=[query], num_to_retrieve=top_k)
    docs: List[str] = []
    if results and hasattr(results[0], "docs"):
        docs = list(results[0].docs)
    debug_map = getattr(hipporag, "_debug_per_query", {}) or {}
    debug_info = debug_map.get(query, {}) if isinstance(debug_map, dict) else {}
    triples = debug_info.get("retrieved_triples", [])
    if not triples:
        triples = debug_info.get("retrieved_triples", [])
    return docs, triples
def main():
    args = parser.parse_args()
    input_json = DEFAULT_INPUT_JSON
    output_json = DEFAULT_OUTPUT_JSON
    top_k = DEFAULT_TOP_K
    hipporag = HippoRAG(
        save_dir=SAVE_DIR,
        llm_model_name=LLM_MODEL_NAME,
        embedding_model_name=EMBEDDING_MODEL_NAME,
    )
    data = load_json(input_json)
    if not isinstance(data, list):
        raise ValueError("error")
    print(f"[INFO] Loaded items: {len(data)}")
    print(f"[INFO] top_k={top_k}")
    print(f"[INFO] input_json={input_json}")
    print(f"[INFO] output_json={output_json}")
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        sentences_1 = item.get("conflict_1", [])
        sentences_2 = item.get("conflict_2", [])
        question_1 = join_sentences_with_space(sentences_1)
        question_2 = join_sentences_with_space(sentences_2)
        docs_1, triples_1 = retrieve_docs_and_triples(hipporag, question_1, top_k=top_k)
        item["conflict_1_retrieval_text_content"] = docs_1
        item["conflict_1_retrieval_triples"] = triples_1
        docs_2, triples_2 = retrieve_docs_and_triples(hipporag, question_2, top_k=top_k)
        item["conflict_2_retrieval_text_content"] = docs_2
        item["conflict_2_retrieval_triples"] = triples_2

        if (idx + 1) % 10 == 0:
            print(f"[INFO] Processed {idx + 1}/{len(data)}")
    save_json(data, output_json)
    print(f"[DONE] Saved to: {output_json}")


if __name__ == "__main__":
    main()
