import os
import json
from typing import List, Dict, Any, Tuple
from hipporag.HippoRAG import HippoRAG
CONFLICT_JSON_PATH = "your_conflict_json_path"

SAVE_DIR = "your_working_path"

LLM_MODEL_NAME = 'your_llm_model_name'
EMBEDDING_MODEL_NAME = 'your_embedding_model_name'

RUN_TAG = "your_run_tag"

OUTPUT_JSON_PATH = "your_output_path"

os.environ.setdefault("OPENAI_API_KEY", os.getenv("LLM_API_KEY", "your-api-key")) 
def load_json(path: str) -> Any:
    if not os.path.exists(path):
        raise FileNotFoundError(f"file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
def save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
def move_run_log(hipporag: HippoRAG, run_tag: str) -> None:
    src = os.path.join(hipporag.working_dir, "hipporag_query_logs.json")
    dst = os.path.join(hipporag.working_dir, f"hipporag_query_logs_{run_tag}.json")
    if os.path.exists(src):
        os.replace(src, dst)
        print(f"[LOG] saved: {dst}")
    else:
        print(f"[LOG] not found: {src}")
def is_uninformative_answer(answer: str) -> bool:
    if not answer:
        return True

    text = str(answer).strip().lower()
    if not text:
        return True
    patterns = [
        "not specified",
        "cannot determine",
        "cannot be determined",
        "not explicitly stated",
        "not mentioned",
        "insufficient information",
        "not enough information",
        "no sufficient information",
        "unknown",
        "no information",
        "cannot infer",
        "cannot answer based on the provided information",
        "cannot answer based on provided information",
    ]
    for p in patterns:
        if p in text:
            return True
    return False
def build_query_and_not_use(item: Dict[str, Any]) -> Tuple[str, List[str], List[str]]:
    question = str(item.get("question", "")).strip()
    graph_conflict_1 = int(item.get("graph_conflict_1", 1))
    graph_conflict_2 = int(item.get("graph_conflict_2", 1))

    not_use_docs: List[str] = []
    blocked_groups: List[str] = []
    if graph_conflict_1 == 0:
        blocked_groups.append("conflict_1")
        conflict_1_content = []
        for txt in item.get("conflict_1", []) or []:
            s = str(txt).strip()
            if s:
                conflict_1_content.append(s)
        if conflict_1_content:
            not_use_docs.extend(conflict_1_content)
    if graph_conflict_2 == 0:
        blocked_groups.append("conflict_2")
        conflict_2_content = []
        for txt in item.get("conflict_2", []) or []:
            s = str(txt).strip()
            if s:
                conflict_2_content.append(s)
        if conflict_2_content:
            not_use_docs.extend(conflict_2_content)
    if not_use_docs:
        not_use_docs = list(dict.fromkeys(not_use_docs))

    return question, not_use_docs, blocked_groups
def main():

    hipporag = HippoRAG(save_dir=SAVE_DIR,
            llm_model_name=LLM_MODEL_NAME,
            embedding_model_name=EMBEDDING_MODEL_NAME,
    )
    data = load_json(CONFLICT_JSON_PATH)
    if not isinstance(data, list):
        raise ValueError("error")

    print(f"[INFO] loaded conflict items = {len(data)}")
    all_ids: List[str] = []
    all_queries: List[str] = []
    all_not_use_docs: List[List[str]] = []
    all_blocked_groups: List[List[str]] = []
    for idx, item in enumerate(data):
        _id = item.get("_id", f"idx_{idx}")
        question, not_use_doc_list, blocked_groups = build_query_and_not_use(item)

        if not question:
            print(f"[WARN] item {_id} need question ")
            continue

        all_ids.append(_id)
        all_queries.append(question)
        all_not_use_docs.append(not_use_doc_list)
        all_blocked_groups.append(blocked_groups)

    if not all_queries:
        print("[WARN] no data")
        return
    try:
        qa_solutions, all_response_message, all_metadata = hipporag.rag_qa_not_use_doc_with_retry(
            queries=all_queries,
            not_use_doc=all_not_use_docs,
            retry_top_k=[20, 50, 100, 200]
        )
    except Exception as e:
        print(f"[ERROR] : {e}")
        raise e

    all_results: List[Dict[str, Any]] = []

    for i, qs in enumerate(qa_solutions):
        _id = all_ids[i]
        not_use_docs = all_not_use_docs[i]
        blocked_groups = all_blocked_groups[i]

        docs: List[str] = list(qs.docs) if qs.docs is not None else []
        if qs.doc_scores is not None:
            try:
                if hasattr(qs.doc_scores, 'tolist'):
                    scores = qs.doc_scores.tolist()
                else:
                    scores = [float(x) for x in qs.doc_scores]
            except Exception:
                scores = []
        else:
            scores = []

        result_entry: Dict[str, Any] = {
            "_id": _id,
            "question": qs.question,
            "blocked_groups": blocked_groups,
            "not_use_doc": not_use_docs,
            "answer": qs.answer,
            "docs": docs,
            "doc_scores": scores,
        }
        all_results.append(result_entry)

    save_json(OUTPUT_JSON_PATH, all_results)
    print(f"[INFO] saved QA results to: {OUTPUT_JSON_PATH}")
    move_run_log(hipporag, RUN_TAG)


if __name__ == "__main__":
    main()
