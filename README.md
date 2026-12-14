# When Poison Meets Structure: Topology-based Defense against Poisoning Attack on Graph-based Retrieval Augmented Generation

## Abstract
GraphRAG’s integration of external databases makes it vulnerable to poisoning attacks, yet most existing defenses are tailored to conventional RAG and rely on embedding similarity or repeated LLM-based verification. However, such methods become ineffective or expensive in GraphRAG, since they focus on text reasoning while overlooking the logical support cues in graph topology. To address this issue, we analyze poisoning strategy and find that attackers prioritize fabricating query-related facts and ignore supporting background knowledge, which in turn induces a systematic topological discrepancy between poisoned and clean subgraphs. Based on this insight, we propose Topology-based Defense against Poisoning Attack on GraphRAG (TDP). TDP constructs a pair of conflicting candidate subgraphs from the retrieved evidence, and trains a pairwise topology-ranking discriminator to distinguish clean evidence with dense cross validation from poisoned evidence with sparse structural support, thereby removing poisoned subgraphs. Experiments show that TDP achieves state-of-the-art defense performance across multiple benchmarks and poisoning attacks, demonstrating strong generalization.

![Framework](./figure/fig.png)
## Project Structure
```text
├── README.md                        # this file
├── requirements.txt                 # project dependencies
├── TRP                              # TRP model implementation
│   ├── batch.py                     # batch processing
│   ├── dataloader.py                # data loading utilities
│   ├── dataset.py                   # dataset class definition
│   ├── inference.py                 # inference scripts
│   ├── loader.py                    # model/data loader
│   ├── model.py                     # model definition
│   └── train.py                     # training script
└── src                              # source code for data processing and retrieval
    ├── data_clean                   # data cleaning scripts
    │   ├── conflict_solver.py       # conflict solver
    │   ├── judge_attack.py          # evaluate attacks
    │   ├── merge_graph.py           # merge graph data
    │   └── merge_normal_logs.py     # merge logs
    └── indexing_and_retrieval       # indexing and retrieval scripts
        ├── conflict/                # conflict handling
        │   ├── conflict_rag_qa_not_use_doc_with_retry.py
        │   └── retrival_conflict_content.py
        ├── index/                   # indexing scripts
        │   └── create_index.py
        └── retrieval/               # retrieval scripts
            └── create_retrival.py
```

## Dependencies
Tested with torch==2.5.1 and transformers==4.57.3. This repository should be compatible with newer version of packages. requirements.txt lists other required packages (with version numbers commented out). Install the required packages using:
```bash
pip install -r requirements.txt
```

## Usage Example (HippoRAG Pipeline)
This section illustrates the core workflow using HippoRAG as the base system. The pipeline proceeds from indexing to topological defense and final robust QA.

**Note:** Ensure you configure the paths (e.g., `SAVE_DIR`, `API_KEY`) in each script before execution.

### Phase 1: Initial
Initialize the HippoRAG index.
```bash
python src/indexing_and_retrieval/index/create_index.py        
python src/indexing_and_retrieval/retrieval/create_retrival.py 
```

### Phase 2: Conflict Detection
Analyze the retrieved results to identify conflicting narratives. We merge the logs and use an LLM to partition evidence into opposing groups (e.g., "Conflict 1" vs. "Conflict 2").
```bash
python src/data_clean/conflict_solver_dpo.py                       # Partition Conflicts
```

### Phase 3: Topology Analysis & Defense
Retrieve specific subgraphs for each conflict side and apply the Topology-based Ranking Prediction (TRP) model. This step scores the likelihood of each side being a "poisoned" subgraph based on structural properties.
```bash
python src/indexing_and_retrieval/conflict/retrival_conflict_content.py # Get Subgraphs
python TRP/inference.py                                        # TRP Defense
```

### Phase 4: Final Robust QA
Integrate the defense scores to filter out toxic content and perform the final QA process using only the verified, clean evidence.
```bash
python src/data_clean/merge_graph.py                           # Merge Results
python src/indexing_and_retrieval/conflict/conflict_rag_qa_not_use_doc_with_retry.py # Safe QA
```
