import json
import os


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    base_dir = "your-dir"
    data_dir = base_dir
    data_output_path = os.path.join(
        data_dir, "your-file-name"
    )
    inference_path = os.path.join(
        data_dir, "your-file-name"
    )
    output_path = os.path.join(
        data_dir, "your-file-name"
    )
    data_output = load_json(data_output_path)
    inference_result = load_json(inference_path)
    inference_index = {}
    for item in inference_result:
        item_id = item.get("_id")
        if item_id is not None:
            inference_index[item_id] = item
    updated_count = 0
    missing_count = 0
    for record in data_output:
        record_id = record.get("_id")
        if record_id is None:
            continue
        source = inference_index.get(record_id)
        if source is None:
            missing_count += 1
            continue
        if "graph_conflict_1" in source:
            record["graph_conflict__1"] = source["graph_conflict_1"]
        if "graph_conflict_2" in source:
            record["graph_conflict_2"] = source["graph_conflict_2"]
        updated_count += 1
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_output, f, ensure_ascii=False, indent=2)
if __name__ == "__main__":
    main()
