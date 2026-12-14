import os
import json
from typing import Any, Dict, List, Union

PROJECT_ROOT = "your-project-dir"
BASE_DIR = os.path.join(PROJECT_ROOT, "your-base-dir")
BASE_FILE_NAME = "your-file-name"
BASE_PATH = os.path.join(BASE_DIR, BASE_FILE_NAME)
LOG_PATH = "your-log-name"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "your-ouput-name")
RESULT_FILE_NAME = "your-result-name"
RESULT_PATH = os.path.join(OUTPUT_DIR, RESULT_FILE_NAME)


def load_json_any(path: str) -> Union[List[Any], Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_list(obj: Union[List[Any], Dict[str, Any]]) -> List[Dict[str, Any]]:
    if isinstance(obj, dict):
        return [obj]
    if isinstance(obj, list):
        out: List[Dict[str, Any]] = []
        for i, x in enumerate(obj):
            if not isinstance(x, dict):
                raise TypeError(f"error")
            out.append(x)
        return out
    raise TypeError(f"error")

def build_query_map(log_items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    qmap: Dict[str, List[Dict[str, Any]]] = {}
    for item in log_items:
        q = item.get("query", "")
        if not isinstance(q, str):
            q = str(q)
        qmap.setdefault(q, []).append(item)
    return qmap

def merge_fields(
    base_items: List[Dict[str, Any]],
    query_map: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    unmatched_questions: List[str] = []
    matched_count = 0
    for base in base_items:
        question = base.get("question", "")
        if not isinstance(question, str):
            question = str(question)
        question_stripped = question.strip()
        candidates = query_map.get(question_stripped)

        if candidates and len(candidates) > 0:
            log_item = candidates.pop(0)
            base["actually_answer"] = log_item.get("answer")
            base["the_actually_retrieved_text_content"] = log_item.get("retrieved_raw")
            base["the_actually_retrieved_triples"] = log_item.get("retrieved_triples")
            base["the_actually_retrieved_retrieved_raw_triples_by_docs"] = log_item.get("retrieved_raw_triples_by_docs")
            matched_count += 1
        else:
            unmatched_questions.append(question)
    print(f"[DONE] matched: {matched_count} / {len(base_items)}")
    print(f"[DONE] unmatched: {len(unmatched_questions)}")
    return base_items

def save_json_array(path: str, data: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
def main() -> None:
    base_obj = load_json_any(BASE_PATH)
    if not isinstance(base_obj, list):
        raise TypeError(f"error")
    for i, x in enumerate(base_obj):
        if not isinstance(x, dict):
            raise TypeError(f"error")
    base_items: List[Dict[str, Any]] = base_obj
    log_obj = load_json_any(LOG_PATH)
    log_items = ensure_list(log_obj)
    query_map = build_query_map(log_items)
    merged = merge_fields(base_items, query_map)
    save_json_array(RESULT_PATH, merged)
    print(f"[SAVED] {RESULT_PATH}")


if __name__ == "__main__":
    main()
