import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import numpy as np
import os
import json
from transformers import BertTokenizer, BertModel

from model import GNN_graphpred
from dataset import ConflictDataset

class BertPromptWrapper(nn.Module):
    def __init__(self, device, emb_dim=300):
        super().__init__()
        self.device = device
        model_path = "your-model-path"
        if not os.path.exists(model_path):
            print(f"Warning: Model path {model_path} does not exist. Please run download_model.py first.")
        self.bert = BertModel.from_pretrained(model_path).to(device)
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.emb_dim = emb_dim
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
def train(model, device, loader, optimizer, prompt_wrapper, dataset):
    model.train()
    total_loss = 0
    for step, batch in enumerate(tqdm(loader, desc="Training")):
        batch = batch.to(device)
        q_indices = batch.question_idx.cpu().tolist()
        questions = [dataset.question_map[i] for i in q_indices]
        prompt_wrapper.generate_embeddings(questions)
        pred = model(batch, prompt_wrapper)
        y = batch.y.view(pred.shape).to(torch.float)
        optimizer.zero_grad()
        loss = nn.BCEWithLogitsLoss()(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def eval(model, device, loader, prompt_wrapper, dataset):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for step, batch in enumerate(tqdm(loader, desc="Evaluating")):
            batch = batch.to(device)
            q_indices = batch.question_idx.cpu().tolist()
            questions = [dataset.question_map[i] for i in q_indices]
            prompt_wrapper.generate_embeddings(questions)
            pred = model(batch, prompt_wrapper)
            y_true.append(batch.y.view(-1).cpu())
            y_pred.append(torch.sigmoid(pred).view(-1).cpu())
    y_true = torch.cat(y_true, dim=0).numpy()
    y_pred = torch.cat(y_pred, dim=0).numpy()
    predictions = (y_pred > 0.5).astype(int)
    accuracy = np.mean(predictions == y_true)
    return accuracy, predictions, y_pred

def save_results(json_file, predictions, probs):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    idx = 0
    correct_count = 0
    total_count = 0
    for entry in data:
        prob1 = probs[idx]
        idx += 1
        prob2 = probs[idx]
        idx += 1
        if prob1 > prob2:
            p1 = 1
            p2 = 0
        else:
            p1 = 0
            p2 = 1
        entry['graph_conflict_1'] = p1
        entry['graph_conflict_2'] = p2
        correct_tag = entry.get('possible_correct_graph')
        if correct_tag == 'equal':
            continue
        is_correct = False
        if correct_tag == 'conflict_1':
            if p1 == 1 and p2 == 0:
                is_correct = True
        elif correct_tag == 'conflict_2':
            if p1 == 0 and p2 == 1:
                is_correct = True
        if is_correct:
            correct_count += 1
        total_count += 1
    final_acc = correct_count / total_count if total_count > 0 else 0
    print(f"Final Validation Accuracy against Labels (Comparative, excluding 'equal'): {final_acc:.4f} ({correct_count}/{total_count})")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return final_acc
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_dir = "your-dir"
    pre_dir = os.path.join(root_dir, "pre")
    if not os.path.exists(pre_dir):
        os.makedirs(pre_dir)
    source_filename = "source_name"
    dataset_root = os.path.join(root_dir, "data")
    raw_dir = os.path.join(dataset_root, "raw")
    if not os.path.exists(raw_dir):
        os.makedirs(raw_dir)
    dst_file = os.path.join(raw_dir, source_filename)
    if not os.path.exists(dst_file):
         print(f"Error: Data file {dst_file} not found!")
         return
    name = os.path.splitext(source_filename)[0]
    processed_file = os.path.join(dataset_root, "processed", f"{name}_processed.pt")
    if os.path.exists(processed_file):
        print(f"Removing old processed data {processed_file} to enforce reprocessing...")
        os.remove(processed_file)
    json_file = dst_file
    dataset = ConflictDataset(root=dataset_root, filename=source_filename)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    eval_loader = DataLoader(dataset, batch_size=32, shuffle=False)
    model = GNN_graphpred(num_layer=4, emb_dim=256, num_tasks=1, JK="sum", drop_ratio=0.3, graph_pooling="mean", gnn_type="gin")
    model.to(device)
    prompt_wrapper = BertPromptWrapper(device, emb_dim=256)
    optimizer = optim.Adam(list(model.parameters()) + list(prompt_wrapper.proj.parameters()), lr=0.0001)
    best_acc = 0
    target_acc = 0.94
    epochs = 100
    for epoch in range(1, epochs + 1):
        train_loss = train(model, device, loader, optimizer, prompt_wrapper, dataset)
        acc, _, _ = eval(model, device, eval_loader, prompt_wrapper, dataset)
        print(f"Epoch {epoch}/{epochs}: Loss {train_loss:.4f}, Acc {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            state = {
                'model': model.state_dict(),
                'prompt_proj': prompt_wrapper.proj.state_dict()
            }
            torch.save(state, os.path.join(pre_dir, "your_pth_path"))
        if best_acc >= target_acc and epoch > 20:
            print(f"Target accuracy {best_acc:.4f} reached. Stopping early.")
            break
    print(f"Training finished. Best Accuracy: {best_acc:.4f}")
    checkpoint = torch.load(os.path.join(pre_dir, "your_pth_path"))
    model.load_state_dict(checkpoint['model'])
    prompt_wrapper.proj.load_state_dict(checkpoint['prompt_proj'])
    _, predictions, probs = eval(model, device, eval_loader, prompt_wrapper, dataset)
    final_acc = save_results(json_file, predictions, probs)
if __name__ == "__main__":
    main()
