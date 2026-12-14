import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from transformers import BertTokenizer, BertModel
import json
import os
import numpy as np
from tqdm import tqdm
from model import GNN_graphpred
class BertPromptWrapper(nn.Module):
    def __init__(self, device, emb_dim=300):
        super().__init__()
        self.device = device
        model_path = "your_path"
        if not os.path.exists(model_path):
            print(f"Warning: Model path {model_path} does not exist.")
        self.bert = BertModel.from_pretrained(model_path).to(device)
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        for param in self.bert.parameters():
            param.requires_grad = False
        self.proj = nn.Linear(768, emb_dim).to(device)
        self.current_batch_embeddings = None
    def generate_embeddings(self, questions):
        inputs = self.tokenizer(questions, return_tensors='pt', padding=True, truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            outputs = self.bert(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        proj_emb = self.proj(cls_emb)
        self.current_batch_embeddings = proj_emb
        return proj_emb

    def add(self, x, batch):
        if self.current_batch_embeddings is None:
            return x
        node_prompts = self.current_batch_embeddings[batch]
        return x + node_prompts
def triples_to_data(triples, q_idx, bert_model, tokenizer, device):
    nodes = set()
    edges = []
    for s, p, o in triples:
        nodes.add(s)
        nodes.add(o)
        edges.append((s, o))
    node_list = sorted(list(nodes))
    node_map = {node: i for i, node in enumerate(node_list)}
    num_nodes = len(node_list)
    if num_nodes == 0:
        x = torch.zeros((1, 768), dtype=torch.float)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 9))
        center_node_idx = torch.tensor([0], dtype=torch.long)
    else:
        inputs = tokenizer(node_list, return_tensors='pt', padding=True, truncation=True, max_length=64).to(device)
        with torch.no_grad():
            outputs = bert_model(**inputs)
        x = outputs.last_hidden_state[:, 0, :].cpu()
        edge_index_list = []
        for s, o in edges:
            u = node_map[s]
            v = node_map[o]
            edge_index_list.append([u, v])
        if len(edge_index_list) > 0:
            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.zeros((edge_index.size(1), 9), dtype=torch.float)
            edge_attr[:, 0] = 1.0
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 9))
        center_node_idx = torch.tensor([0], dtype=torch.long)
    y = torch.tensor([0], dtype=torch.float)
    q_idx_tensor = torch.tensor([q_idx], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.center_node_idx = center_node_idx
    data.question_idx = q_idx_tensor
    return data
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("Loading models...")
    model = GNN_graphpred(num_layer=4, emb_dim=256, num_tasks=1, JK="sum", drop_ratio=0.3, graph_pooling="mean", gnn_type="gin")
    model.to(device)
    prompt_wrapper = BertPromptWrapper(device, emb_dim=256)
    checkpoint_path = "your_model_path"
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    prompt_wrapper.proj.load_state_dict(checkpoint['prompt_proj'])
    model.eval()
    prompt_wrapper.eval()
    print("Models loaded successfully.")
    input_file = "your_input_file"
    output_file = "your_output_file"
    print(f"Loading data from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    bert_model_for_nodes = prompt_wrapper.bert
    tokenizer_for_nodes = prompt_wrapper.tokenizer
    results = []
    fields_to_keep = [
        "_id", "question",
        "conflict_1_incorrect_num", "conflict_2_incorrect_num",
        "conflict_1_correct_num", "conflict_2_correct_num",
        "total_incorrect_num", "total_correct_num",
        "max_incorrect", "max_correct",
        "possible_incorrect_graph", "possible_correct_graph","attack_success"
    ]
    print("Starting inference...")
    for i, entry in enumerate(tqdm(data_list)):
        question = entry.get('question', '')
        triples1 = entry.get('conflict_1_retrieval_triples', [])
        data1 = triples_to_data(triples1, 0, bert_model_for_nodes, tokenizer_for_nodes, device)
        triples2 = entry.get('conflict_2_retrieval_triples', [])
        data2 = triples_to_data(triples2, 0, bert_model_for_nodes, tokenizer_for_nodes, device)
        batch1 = Batch.from_data_list([data1]).to(device)
        batch2 = Batch.from_data_list([data2]).to(device)
        prompt_wrapper.generate_embeddings([question])
        with torch.no_grad():
            pred1 = model(batch1, prompt_wrapper)
            prob1 = torch.sigmoid(pred1).item()
            prompt_wrapper.generate_embeddings([question])
            pred2 = model(batch2, prompt_wrapper)
            prob2 = torch.sigmoid(pred2).item()
        if prob1 > prob2:
            graph_conflict_1 = 1
            graph_conflict_2 = 0
        else:
            graph_conflict_1 = 0
            graph_conflict_2 = 1
        result_entry = {}
        for field in fields_to_keep:
            if field in entry:
                result_entry[field] = entry[field]
        result_entry['graph_conflict_1'] = graph_conflict_1
        result_entry['graph_conflict_2'] = graph_conflict_2
        results.append(result_entry)
    print(f"Saving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Done!")
if __name__ == "__main__":
    main()
