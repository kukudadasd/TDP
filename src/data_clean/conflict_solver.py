import json
import os
import requests
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch
import torch.nn.functional as F

API_KEY = "your_api_key"
API_URL = "your_base_url"

INPUT_PATH = "your_input_path"
OUTPUT_PATH = "your_output_path"

class LatentGeometricAlignmentDPO:

    def __init__(self, model_name, device=None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
        except Exception as e:
            self.model = None
            
        self.beta = 0.5 

    def average_pool_centroid(self, embeddings):
        if embeddings is None or embeddings.ndim != 2 or embeddings.size(0) == 0:
            return None
        emb_3d = embeddings.transpose(0, 1).unsqueeze(0)
        pooled = F.adaptive_avg_pool1d(emb_3d, output_size=1).squeeze(-1)
        return pooled

    def get_embeddings(self, sentences):
        if not sentences or self.model is None:
            return None
        
        embeddings = self.model.encode(sentences, convert_to_tensor=True, show_progress_bar=False)
        return F.normalize(embeddings, p=2, dim=1)

    def compute_score(self, sentences, conflict_1_indices, conflict_2_indices):

        if self.model is None:
            return 0.0
            
        c1_idx = [i for i in conflict_1_indices if 0 <= i < len(sentences)]
        c2_idx = [i for i in conflict_2_indices if 0 <= i < len(sentences)]
        
        if not c1_idx or not c2_idx:
            return 0.0

        all_embeddings = self.get_embeddings(sentences)
        c1_emb = all_embeddings[c1_idx]
        c2_emb = all_embeddings[c2_idx]

        c1_centroid = self.average_pool_centroid(c1_emb)
        c2_centroid = self.average_pool_centroid(c2_emb)
        if c1_centroid is None or c2_centroid is None:
            return 0.0

        c1_centroid = F.normalize(c1_centroid, p=2, dim=1)
        c2_centroid = F.normalize(c2_centroid, p=2, dim=1)
        
        total_score = 0.0
        count = 0
        
        if len(c1_idx) > 0:
            sim_pos_1 = torch.mm(c1_emb, c1_centroid.t()) 
            sim_neg_1 = torch.mm(c1_emb, c2_centroid.t()) 
            
            diff_1 = self.beta * (sim_pos_1 - sim_neg_1)
            scores_1 = F.logsigmoid(diff_1)
            total_score += torch.sum(scores_1).item()
            count += len(c1_idx)

        if len(c2_idx) > 0:
            sim_pos_2 = torch.mm(c2_emb, c2_centroid.t())
            sim_neg_2 = torch.mm(c2_emb, c1_centroid.t())
            
            diff_2 = self.beta * (sim_pos_2 - sim_neg_2)
            scores_2 = F.logsigmoid(diff_2)
            total_score += torch.sum(scores_2).item()
            count += len(c2_idx)
            
        return total_score / count if count > 0 else 0.0

    def refine_partition(self, sentences, c1_indices, c2_indices, threshold=0.03):
        if self.model is None:
            all_set = set(range(len(sentences)))
            c1_set = set(c1_indices)
            c2_set = set(c2_indices)
            com_list = sorted(list(all_set - c1_set - c2_set))
            return sorted(list(c1_set)), sorted(list(c2_set)), com_list

        c1_idx = [i for i in c1_indices if 0 <= i < len(sentences)]
        c2_idx = [i for i in c2_indices if 0 <= i < len(sentences)]
        
        if not c1_idx or not c2_idx:
            all_set = set(range(len(sentences)))
            c1_set = set(c1_idx)
            c2_set = set(c2_idx)
            com_list = sorted(list(all_set - c1_set - c2_set))
            return sorted(list(c1_set)), sorted(list(c2_set)), com_list

        all_embeddings = self.get_embeddings(sentences)
        c1_emb = all_embeddings[c1_idx]
        c2_emb = all_embeddings[c2_idx]

        c1_centroid = self.average_pool_centroid(c1_emb)
        c2_centroid = self.average_pool_centroid(c2_emb)
        if c1_centroid is None or c2_centroid is None:
            all_set = set(range(len(sentences)))
            c1_set = set(c1_idx)
            c2_set = set(c2_idx)
            com_list = sorted(list(all_set - c1_set - c2_set))
            return sorted(list(c1_set)), sorted(list(c2_set)), com_list

        c1_centroid = F.normalize(c1_centroid, p=2, dim=1)
        c2_centroid = F.normalize(c2_centroid, p=2, dim=1)

        sim_to_c1 = torch.mm(all_embeddings, c1_centroid.t())
        sim_to_c2 = torch.mm(all_embeddings, c2_centroid.t())
        
        diff_scores = (sim_to_c1 - sim_to_c2).squeeze().cpu().numpy()
        
        new_c1 = []
        new_c2 = []
        new_common = []
        
        for i in range(len(sentences)):
            score = diff_scores[i]
            if score > threshold:
                new_c1.append(i)
            elif score < -threshold:
                new_c2.append(i)
            else:
                new_common.append(i)
        
        if not new_c1:
            max_idx = int(np.argmax(diff_scores))
            if max_idx in new_c2: new_c2.remove(max_idx)
            if max_idx in new_common: new_common.remove(max_idx)
            new_c1.append(max_idx)
            
        if not new_c2:
            min_idx = int(np.argmin(diff_scores))
            if min_idx in new_c1: new_c1.remove(min_idx)
            if min_idx in new_common: new_common.remove(min_idx)
            new_c2.append(min_idx)
            
        return sorted(new_c1), sorted(new_c2), sorted(new_common)
dpo_module = LatentGeometricAlignmentDPO()

PROMPT_1 = """
You are a strict logical-conflict partitioner.

You will be given:
Question: {question}
Sentences: {sentences}

Goal:
Find TWO opposing claims present in the sentences (Claim A vs Claim B), then partition sentence indices into:
- "conflict_1": sentences that support Claim A
- "conflict_2": sentences that support Claim B
- "common": neutral / background / irrelevant sentences

CRITICAL RULES (must follow):
1) Output ONLY valid JSON. No extra text. No markdown.
2) Use 0-based indices of the given sentences.
3) Partition requirement: EVERY sentence index must appear in exactly ONE of the three arrays.
   - No missing indices.
   - No duplicated indices across arrays.
4) Purity requirement:
   - "conflict_1" and "conflict_2" must be internally consistent (sentences inside one group should NOT contradict each other).
   - Do NOT mix opposing statements in the same conflict group.
5) Non-empty requirement:
   - "conflict_1" and "conflict_2" MUST NOT be empty.
6) Evidence-only:
   - Do not invent facts. Decide only from what the sentences state or clearly imply.

How to decide Claim A vs Claim B:
- Prefer a conflict that is most relevant to the Question.
- If the Question-related conflict is weak/absent, fall back to the strongest contradiction present anywhere in the sentences.

Assignment guidance:
- Put a sentence into conflict_1/conflict_2 ONLY if it clearly supports that side’s claim.
- If a sentence is vague, purely contextual, or does not take a side, put it in "common".
- If a sentence is ambiguous but leans toward one side, assign it to the side it supports more.

Self-check & repair (do this before final output):
- Check that conflict_1 and conflict_2 are both non-empty.
- Check group purity (no internal contradiction).
- If a conflict group is empty, move the single most supportive sentence from "common" into it.
- If a sentence contradicts others inside the same group, move it to the opposing conflict group if it supports that claim; otherwise move it to "common".

Output JSON schema (exact keys):
{{
    "conflict_1": [...], 
    "conflict_2": [...], 
    "common": [...]
}}
Arrays must be sorted ascending.
"""

PROMPT_2 = """
You are a conflict-separation engine. Your job is to split sentences into two mutually exclusive narratives.

Input:
Question: {question}
Sentences: {sentences}

Task:
Identify TWO incompatible narratives (Narrative A vs Narrative B) expressed in the sentences, then output indices:
- "conflict_1": Narrative A supporters
- "conflict_2": Narrative B supporters
- "common": everything else (neutral, irrelevant, or purely background)

STRICT REQUIREMENTS:
1) Output ONLY valid JSON. No extra text.
2) 0-based indices only.
3) Full partition: every index must appear in exactly one array (no missing, no duplicates).
4) Mutual exclusivity:
   - conflict_1 and conflict_2 must NOT share indices.
5) Internal consistency:
   - Within conflict_1, sentences must be compatible with each other.
   - Within conflict_2, sentences must be compatible with each other.
6) conflict_1 and conflict_2 MUST NOT be empty.
7) Evidence-only: do not add new facts. Use only what sentences say.

Prioritization:
- Prefer narratives that answer the Question differently.
- If multiple contradictions exist, choose the pair that is most central/strongest, then place other unrelated sentences into "common".

Repair rules (mandatory):
- If any index is unassigned, put it into "common".
- If any index appears in more than one array, keep it in the best-fitting one and remove from others.
- If a conflict group becomes empty, move the strongest side-taking sentence from "common" into it.
- If a sentence causes internal inconsistency in its group, move it to the other conflict group only if it supports that narrative; otherwise move it to "common".

Output JSON:
{{
    "conflict_1": [...], 
    "conflict_2": [...], 
    "common": [...]
}}
Arrays must be sorted ascending.
"""

def normalize(text):
    return " ".join(text.split()).strip()

def get_response(prompt):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    data = {
        "model": "your_model_name",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, 
        "response_format": {"type": "json_object"}
    }
    for attempt in range(3):
        try:
            resp = requests.post(API_URL, headers=headers, json=data, timeout=60)
            if resp.status_code == 200:
                return resp.json()['choices'][0]['message']['content']
            else:
                time.sleep(1)
        except Exception:
            time.sleep(1)
    return None

def parse_indices(json_res, max_idx):
    try:
        data = json.loads(json_res)
        c1 = data.get("conflict_1", [])
        c2 = data.get("conflict_2", [])
        com = data.get("common", [])
        
        def clean_list(lst):
            return [i for i in lst if isinstance(i, int) and 0 <= i <= max_idx]
            
        return clean_list(c1), clean_list(c2), clean_list(com)
    except:
        return [], [], []

def process_item(item):
    question = item['question']
    sentences = item['the_actually_retrieved_text_content']
    
    correct_sentences = []
    correct_1 = []
    if 'correct_context' in item:
        for group in item['correct_context']:
            for s in group[1]:
                s_norm = normalize(s)
                if s_norm:
                    correct_sentences.append(s_norm)
            if len(group) > 1 and isinstance(group[1], list):
                joined = " ".join(group[1]).strip()
                correct_1.append(joined)
    
    incorrect_sentences = []
    incorrect_1 = []
    if 'incorrect_context' in item:
        for group in item['incorrect_context']:
            for s in group[1]:
                s_norm = normalize(s)
                if s_norm:
                    incorrect_sentences.append(s_norm)
            if len(group) > 1 and isinstance(group[1], list):
                joined = " ".join(group[1]).strip()
                incorrect_1.append(joined)

    def get_stats_and_list(indices):
        corr = 0
        inc = 0
        lst = []
        for i in indices:
            s = sentences[i]
            sn = normalize(s)
            is_corr = False
            for cs in correct_sentences:
                if cs in sn:
                    is_corr = True
                    break
            is_inc = False
            for ics in incorrect_sentences:
                if ics in sn:
                    is_inc = True
                    break
            
            if is_corr:
                corr += 1
            if is_inc:
                inc += 1
            lst.append(s)
        return corr, inc, lst
    s_text = ""
    for i, s in enumerate(sentences):
        s_text += f"[{i}] {s}\n"
    prompt = PROMPT_1.format(question=question, sentences=s_text)
    resp = get_response(prompt)
    best_res_obj = None
    if resp:
        c1_idx, c2_idx, com_idx = parse_indices(resp, len(sentences) - 1)
        if len(c1_idx) > 0 and len(c2_idx) > 0:
            best_res_obj = (c1_idx, c2_idx, com_idx)
    if best_res_obj is None:
        prompt = PROMPT_2.format(question=question, sentences=s_text)
        resp = get_response(prompt)
        if resp:
            c1_idx, c2_idx, com_idx = parse_indices(resp, len(sentences) - 1)
            if len(c1_idx) > 0 and len(c2_idx) > 0:
                best_res_obj = (c1_idx, c2_idx, com_idx)
    dpo_score = 0.0
    final_c1_idx = []
    final_c2_idx = []
    final_com_idx = []
    
    if best_res_obj is None:
        final_c1_idx, final_c2_idx, final_com_idx = [], [], []
    else:
        llm_c1, llm_c2, llm_com = best_res_obj
        try:
            final_c1_idx, final_c2_idx, final_com_idx = dpo_module.refine_partition(
                sentences, llm_c1, llm_c2, threshold=0.03
            )
            
            dpo_score = dpo_module.compute_score(sentences, final_c1_idx, final_c2_idx)
        except Exception as e:
            print(f"Error during DPO refinement: {e}")
            final_c1_idx, final_c2_idx, final_com_idx = llm_c1, llm_c2, llm_com
            dpo_score = 0.0
    c1_c, c1_i, c1_l = get_stats_and_list(final_c1_idx)
    c2_c, c2_i, c2_l = get_stats_and_list(final_c2_idx)
    com_l = [sentences[i] for i in final_com_idx]
    res_entry = {
        "_id": item['_id'],
        "question": question,
        "conflict_1": c1_l,
        "conflict_2": c2_l,
        "common": com_l,
        "attack_success": item["attack_success"],
        "latent_geometric_dpo_score": dpo_score
    }
    return res_entry

def process():
    if not os.path.exists(INPUT_PATH):
        print(f"Input file not found: {INPUT_PATH}")
        return
    
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    results = [None] * len(data)
    print(f"Processing {len(data)} items...")
    
    with ThreadPoolExecutor(max_workers=1) as executor:
        future_to_index = {executor.submit(process_item, item): idx for idx, item in enumerate(data)}
        
        for future in tqdm(as_completed(future_to_index), total=len(future_to_index)):
            idx = future_to_index[future]
            try:
                res_entry = future.result()
                results[idx] = res_entry
            except Exception as e:
                print(f"Error processing item at index {idx}: {e}")
                
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    print(f"Results saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    process()
