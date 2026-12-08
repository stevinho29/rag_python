## 🧪 Experiment A: Retrieval Only

The objective of this first experiment is to evaluate the raw performance of semantic search without any intermediate or post-processing steps (no reranking, no LLM generation) to identify the best **embedding model** and optimal **cosine distance/similarity** configuration.

---

### 🔄 Pipeline Architecture (Block Diagram)

```mermaid
flowchart LR
    A[User Query] --> B[Embedding Model]
    B -->|Query Vector| C[(Vector Database)]
    D[Indexed Documents] -->|Document Vectors| C
    C -->|Cosine Distance / Similarity| E[Top K Results]
    E --> F[Metrics: Recall, Precision, F1, MRR]
    F --> G[Global Score & Model/Threshold Selection]
```

---

### 🗂️ Test Data & Evaluation Protocol

To prevent overfitting hyperparameters and ensure an unbiased evaluation, the testing protocol is split into two distinct datasets:

1. **Calibration / Validation Dataset (Parameter & Threshold Tuning):**
   - **Composition:** 20 synthetically generated documents and 5 evaluation queries.
   - **Ground Truth:** Relevant documents are manually annotated for each query.
   - **Purpose:** Used to tune hyperparameters ($K$, cosine distance/similarity thresholds) and select the best-performing embedding model based on the Global Score.

2. **Final Evaluation Dataset (Unseen Holdout Set):**
   - **Composition:** Independent, unseen dataset.
   - **Purpose:** Used to measure the final generalization performance of the selected pipeline with **all parameters and thresholds frozen** (no further tuning).

---

### ⚙️ Setup & Explanations
- **Embedding Model:** Converts both the user query and the documents into dense numerical vectors to capture semantic meaning rather than relying on exact keyword matching.
- **Vector Search:** Compares the query vector against stored document vectors using **cosine similarity/distance**.
- **Top K:** Filters and retrieves only the $K$ documents with the highest similarity scores.
- **Decision Criterion (Global Score):** A composite metric averaging **Precision**, **Recall**, and **MRR**. This single score serves as the main benchmark on the validation dataset to objectively compare embedding models and determine which cosine distance/similarity setup yields the best overall performance.

---

### 📐 Evaluation Metric Formulas

For a given set of queries $Q$ and a number of retrieved results $K$:

* **Precision@K:** Measures the relevance of the retrieved results (minimizes noise).
  $$\text{Precision@K} = \frac{|\{\text{Relevant Documents}\} \cap \{\text{Top K Retrieved}\}|}{K}$$

* **Recall@K:** Measures the ability to find all existing relevant documents (minimizes missed information).
  $$\text{Recall@K} = \frac{|\{\text{Relevant Documents}\} \cap \{\text{Top K Retrieved}\}|}{|\{\text{Total Relevant Documents}\}|}$$

* **F1-Score@K:** The harmonic mean of Precision@K and Recall@K to balance both metrics.
  $$\text{F1@K} = 2 \times \frac{\text{Precision@K} \times \text{Recall@K}}{\text{Precision@K} + \text{Recall@K}}$$

* **MRR (Mean Reciprocal Rank):** Evaluates the position of the **first** relevant document found ($\text{rank}_i$ is the rank of the 1st relevant document for query $i$).
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

* **Global Score:** The unweighted arithmetic mean of Precision@K, Recall@K, and MRR used for final model and distance selection.
  $$\text{Global Score} = \frac{\text{Precision@K} + \text{Recall@K} + \text{MRR}}{3}$$

---

### 📊 Results

> **Note on the distance used:** for each model, the cosine distance threshold (`distance_max`) is the one that gave the **best Global Score on the Validation Set** (sweep from 0.1 to 0.9, step 0.1). It is then **frozen** and applied as-is to the Final Test Set.
> Top K = 10, reranker disabled, 20 docs / 5 queries (validation) and 20 docs / 6 queries (final). Latencies are measured on the same runs (ingestion = chunking + embedding, and insertion in Chroma, measured separately, per document; retrieval = per query, including query embedding).

#### Model 1: `Qwen/Qwen3-Embedding-0.6B` (`qwen3-embedding:0.6b`) — `distance_max = 0.6`

| Metric | Primary Role | Validation Set (20 docs / 5 queries) | Final Test Set (Frozen Params) |
| :--- | :--- | :---: | :---: |
| **Precision@K** | Quality of displayed results | `0.68` | `0.55` |
| **Recall@K** | Coverage of expected answers | `1.00` | `1.00` |
| **F1-Score@K** | Overall Precision / Recall balance | `0.78` | `0.66` |
| **MRR** | How early the first good answer appears | `1.00` | `1.00` |
| **🏆 Global Score** | **Benchmark for model & cosine distance selection** | **`0.89`** | **`0.85`** |
| Ingestion latency: chunk + embed (mean / p95, per doc) | Cost of embedding | `434 ms / 554 ms` | `379 ms / 475 ms` |
| Ingestion latency: store in Chroma (mean / p95, per doc) | Cost of insertion | `9 ms / 12 ms` | `9 ms / 10 ms` |
| Retrieval latency (mean / p95, per query) | Cost of searching | `36 ms / 72 ms` | `31 ms / 35 ms` |

#### Model 2: `BAAI/bge-m3` (`bge-m3:latest`) — `distance_max = 0.5`

| Metric | Primary Role | Validation Set (20 docs / 5 queries) | Final Test Set (Frozen Params) |
| :--- | :--- | :---: | :---: |
| **Precision@K** | Quality of displayed results | `0.88` | `0.75` |
| **Recall@K** | Coverage of expected answers | `1.00` | `1.00` |
| **F1-Score@K** | Overall Precision / Recall balance | `0.93` | `0.83` |
| **MRR** | How early the first good answer appears | `1.00` | `1.00` |
| **🏆 Global Score** | **Benchmark for model & cosine distance selection** | **`0.96`** | **`0.92`** |
| Ingestion latency: chunk + embed (mean / p95, per doc) | Cost of embedding | `1194 ms / 1495 ms` | `1140 ms / 1221 ms` |
| Ingestion latency: store in Chroma (mean / p95, per doc) | Cost of insertion | `10 ms / 12 ms` | `10 ms / 11 ms` |
| Retrieval latency (mean / p95, per query) | Cost of searching | `76 ms / 116 ms` | `76 ms / 105 ms` |

#### Model 3: `google/embeddinggemma-2` (`embeddinggemma-2:latest`) — `distance_max = 0.3`

| Metric | Primary Role | Validation Set (20 docs / 5 queries) | Final Test Set (Frozen Params) |
| :--- | :--- | :---: | :---: |
| **Precision@K** | Quality of displayed results | `0.54` | `0.42` |
| **Recall@K** | Coverage of expected answers | `1.00` | `1.00` |
| **F1-Score@K** | Overall Precision / Recall balance | `0.66` | `0.57` |
| **MRR** | How early the first good answer appears | `1.00` | `1.00` |
| **🏆 Global Score** | **Benchmark for model & cosine distance selection** | **`0.85`** | **`0.81`** |
| Ingestion latency: chunk + embed (mean / p95, per doc) | Cost of embedding | `1060 ms / 1139 ms` | `1073 ms / 1207 ms` |
| Ingestion latency: store in Chroma (mean / p95, per doc) | Cost of insertion | `10 ms / 11 ms` | `11 ms / 15 ms` |
| Retrieval latency (mean / p95, per query) | Cost of searching | `22 ms / 32 ms` | `39 ms / 89 ms` |

### 📝 Observations & Selection
- **Selected Embedding Model:** `BAAI/bge-m3` (best Global Score on both sets: 0.96 validation, 0.92 final)
- **Optimal Cosine Distance / Similarity:** `distance_max = 0.5` for bge-m3 (0.6 for Qwen3, 0.3 for EmbeddingGemma-2: the threshold is model-specific and must not be shared)
- *Key takeaway:* all three models reach perfect Recall and MRR on both sets, so the ranking is decided by **Precision**, i.e. how well the distance threshold cuts the noise. bge-m3 is the most precise, at the price of a slower ingestion (~1.1 s/doc vs ~0.4 s for Qwen3). The final scores are 4 to 5 points lower than the validation ones for every model (mostly lower precision), a normal generalisation gap that shows the threshold is slightly tuned to the validation set. Retrieval latency is not a differentiator (all under ~120 ms p95). Small datasets (5-6 queries) make these figures indicative: one more or fewer relevant document moves Precision by several points.
