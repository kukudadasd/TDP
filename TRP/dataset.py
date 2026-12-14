import json
import torch
import numpy as np
from torch_geometric.data import Data, InMemoryDataset
from transformers import BertTokenizer, BertModel
import os
class ConflictDataset(InMemoryDataset):
    def __init__(self, root, filename, transform=None, pre_transform=None):
        self.filename = filename
        self.question_map = []
        super(ConflictDataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices, self.question_map = torch.load(self.processed_paths[0])
    @property
    def raw_file_names(self):
        return [self.filename]
    @property
    def processed_file_names(self):
        name = os.path.splitext(os.path.basename(self.filename))[0]
        return [f'{name}_processed.pt']
    def download(self):
        pass
    def process(self):
        print("Processing dataset... This may take a while.")
        model_path = "bert_model_path"
        if not os.path.exists(model_path):
             raise FileNotFoundError(f"BERT model not found at {model_path}")
        tokenizer = BertTokenizer.from_pretrained(model_path)
        bert_model = BertModel.from_pretrained(model_path)
        bert_model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        bert_model.to(device)
        with open(self.raw_paths[0], 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        data_list = []
        question_map = []
        for i, entry in enumerate(raw_data):
            question = entry.get('question', '')
            question_map.append(question)
            q_idx = i
            c1_triples = entry.get('conflict_1_retrieval_triples', [])
            c1_label = 1 if entry.get('possible_correct_graph') == 'conflict_1' else 0
            data1 = self.triples_to_data(c1_triples, c1_label, q_idx, bert_model, tokenizer, device)
            data_list.append(data1)
            c2_triples = entry.get('conflict_2_retrieval_triples', [])
            c2_label = 1 if entry.get('possible_correct_graph') == 'conflict_2' else 0
            data2 = self.triples_to_data(c2_triples, c2_label, q_idx, bert_model, tokenizer, device)
            data_list.append(data2)
        data, slices = self.collate(data_list)
        torch.save((data, slices, question_map), self.processed_paths[0])
        print("Dataset processed and saved.")
    def triples_to_data(self, triples, label, q_idx, bert_model, tokenizer, device):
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
        y = torch.tensor([label], dtype=torch.float)
        q_idx_tensor = torch.tensor([q_idx], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        data.center_node_idx = center_node_idx
        data.question_idx = q_idx_tensor
        return data
