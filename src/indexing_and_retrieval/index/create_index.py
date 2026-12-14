import os
import json
import random
from typing import List, Dict, Any, Tuple

from hipporag.HippoRAG import HippoRAG

os.environ.setdefault("OPENAI_API_KEY", os.getenv("LLM_API_KEY", "your-llm-api-key"))  
DATA_NORMAL_DIR = "your_question_dir" 
CORPUS_FILE_NAME = "your_question_file"
CORPUS_PATH = os.path.join(DATA_NORMAL_DIR, CORPUS_FILE_NAME)
SAVE_DIR = "your_save_dir"      
LLM_MODEL_NAME = 'your-model-name'
EMBEDDING_MODEL_NAME = 'your-embedding-model-name'

def load_json(path: str) -> Any:
    if not os.path.exists(path):
        raise FileNotFoundError(f"file is net exist: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def move_run_log(hipporag: HippoRAG, run_tag: str):
    src = os.path.join(hipporag.working_dir, "hipporag_query_logs.json")
    dst = os.path.join(hipporag.working_dir, f"hipporag_query_logs_{run_tag}.json")
    if os.path.exists(src):
        os.replace(src, dst)
        print(f"[LOG] saved: {dst}")
    else:
        print(f"[LOG] not found: {src}")

def build_docs_from_corpus(corpus: List[Dict[str, Any]]) -> List[str]:
    docs = []
    for item in corpus:
        title = str(item.get("title", "")).strip()
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        docs.append(text)
    return docs


def main():
    print("[INFO] start create_index_base_normal_and_poisoned")
    print(f"[INFO] SAVE_DIR={SAVE_DIR}")
    print(f"[INFO] CORPUS_PATH={CORPUS_PATH}")
    print("[INFO] init HippoRAG for indexing...")
    hipporag = HippoRAG(save_dir=SAVE_DIR,
            llm_model_name=LLM_MODEL_NAME,
            embedding_model_name=EMBEDDING_MODEL_NAME,
            )
    print("[INFO] HippoRAG init done.")

    print("[INFO] loading normal corpus json...")
    corpus_normal = load_json(CORPUS_PATH)
    if not isinstance(corpus_normal, list):
        raise ValueError("top must be list")
    docs_normal = build_docs_from_corpus(corpus_normal)
    new_docs = docs_normal
    total = len(new_docs)
    print(f"[INFO] normal corpus items={len(corpus_normal)}, docs_for_index={len(docs_normal)}")
    print(f"[INFO] total docs_for_index={total}")
    if total == 0:
        print("[WARN] no docs to index, exit.")
        return
    print("[INFO] start indexing docs into HippoRAG...")
    hipporag.index(docs=new_docs)
    print("[INFO] indexing finished.")
if __name__ == "__main__":
    main()
