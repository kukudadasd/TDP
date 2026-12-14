
import os
import json
from typing import List, Dict, Any, Tuple
from hipporag.HippoRAG import HippoRAG

os.environ.setdefault("OPENAI_API_KEY", os.getenv("LLM_API_KEY", "your_openai_api_key"))  

QA_PATH = "your_question_path"
SAVE_DIR = "your_working_dir" 
LLM_MODEL_NAME = 'your-model-name '  
EMBEDDING_MODEL_NAME = 'your-model-name'

RUN_TAG = "your_run_tag"

def load_json(path: str) -> Any:
    if not os.path.exists(path):
        raise FileNotFoundError(f"no file path: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def move_run_log(hipporag: HippoRAG, run_tag: str):
    src = os.path.join(hipporag.working_dir, "hipporag_query_logs.json")
    dst = os.path.join(hipporag.working_dir, f"hipporag_query_logs_{run_tag}.json")
    if os.path.exists(src):
        os.replace(src, dst)
        print(f"[LOG] saved: {dst}")
    else:
        print(f"[LOG] not found: {src}（ HippoRAG.rag_qa ）")

def build_gold_from_item(item: Dict[str, Any]) -> Tuple[str, List[str], List[str]]:
    query = str(item.get("question", "")).strip()

    ans = str(item.get("answer", "")).strip()
    gold_answer_1d = [str(ans).strip()] if ans is not None else [""]
    gold_docs: List[str] = []
    context = item.get("context", []) or []
    if isinstance(context, list):
        for pair in context:
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            title = str(pair[0]).strip()
            sents = pair[1] if isinstance(pair[1], list) else []

            for s in sents:
                sent = str(s).strip()
                if not sent:
                    continue
                gold_docs.append(sent)

    return query, gold_docs, gold_answer_1d
def main():

    hipporag = HippoRAG(save_dir=SAVE_DIR,
            llm_model_name=LLM_MODEL_NAME,
            embedding_model_name=EMBEDDING_MODEL_NAME,
            )
    qa_data = load_json(QA_PATH)
    if not isinstance(qa_data, list):
        raise ValueError("photpotqa.json must is list")

    sampled = qa_data
    print(f"[INFO] qa items={len(qa_data)}, sampled={len(sampled)}")

    queries: List[str] = []
    gold_docs: List[List[str]] = []
    gold_answers: List[List[str]] = []
    for item in sampled:
        q, gdocs, gans_1d = build_gold_from_item(item)
        if not q:
            continue
        queries.append(q)
        gold_docs.append(gdocs)
        gold_answers.append(gans_1d)
    results = hipporag.rag_qa(queries=queries, gold_docs=gold_docs, gold_answers=gold_answers)
    try:
        print("[INFO] rag_qa_topK tail:", results[-2:])
    except Exception:
        print("[INFO] rag_qa_topK done.")

    move_run_log(hipporag, RUN_TAG)

if __name__ == "__main__":
    main()
