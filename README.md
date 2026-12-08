# RAG API

API de **Retrieval-Augmented Generation** (RAG) construite avec FastAPI. Elle permet d'ingérer des documents (TXT, Markdown, PDF, DOCX), de les indexer dans une base vectorielle, puis de poser des questions auxquelles un LLM répond en s'appuyant uniquement sur les documents retrouvés, avec citation des sources.

## Fonctionnalités

- **Ingestion** de documents (`text/plain`, `text/markdown`, `application/pdf`, DOCX) avec métadonnées personnalisées
- **Découpage** en chunks par tokens (`RecursiveCharacterTextSplitter` + tokenizer du modèle d'embedding)
- **Recherche sémantique** dans ChromaDB (distance cosinus), avec filtres sur métadonnées et sur le contenu
- **Reranking** par cross-encoder (`BAAI/bge-reranker-large`), désactivable
- **Génération** de réponses via un LLM local (Ollama, API compatible OpenAI) avec citation des sources
- **Migration** des données d'une collection à une autre lors d'un changement de modèle d'embedding
- **Évaluation** de la qualité du RAG avec [DeepEval](https://github.com/confident-ai/deepeval)

## Architecture

```
            ┌────────────┐  upload   ┌───────────┐  embeddings  ┌──────────┐
 Client ──▶ │  FastAPI   │ ───────▶  │ Ingestion │ ───────────▶ │  Ollama  │
            │  (rag_api) │           └─────┬─────┘              └──────────┘
            │            │                 │ chunks + vecteurs
            │            │                 ▼
            │            │  explain  ┌───────────┐
            │            │ ───────▶  │ ChromaDB  │
            └────────────┘           └─────┬─────┘
                  ▲                        │ top_k
                  │ réponse          ┌─────▼─────┐   contexte   ┌──────────┐
                  └──────────────────│ Reranker  │ ───────────▶ │  Ollama  │
                                     └───────────┘              │  (LLM)   │
                                                                └──────────┘
```

```
app/
├── main.py               # Routes FastAPI
├── settings.py           # Configuration (modèles, hôtes, chunking)
├── chunk.py              # Découpage du texte en chunks
├── extractor.py          # Extraction de texte (txt, md, pdf, docx)
├── cross_encoder.py      # Reranking
├── entities.py           # Modèles de données
├── domain/
│   ├── ingestion.py      # Pipeline d'ingestion
│   └── retrieval.py      # Récupération du contexte
├── infrastructure/
│   ├── chroma.py         # Collections ChromaDB et migration
│   ├── knowledge_base_repository.py
│   └── llm.py            # Clients embeddings / complétion
└── tests/                # Tests API, retrieval et génération (DeepEval)
```

## Prérequis

- Python **3.13+** et [uv](https://docs.astral.sh/uv/)
- Docker et Docker Compose
- Les modèles Ollama utilisés (à télécharger une fois les conteneurs lancés) :
  - `qwen3:0.6b` (génération)
  - `qwen3-embedding:0.6b` (embeddings)

## Démarrage

Depuis la racine du dépôt :

```bash
docker compose up -d --build
```

Services lancés :

| Service   | Rôle                       | Port hôte |
|-----------|----------------------------|-----------|
| `rag_api` | API FastAPI                | 8000      |
| `chroma`  | Base vectorielle           | 8001      |
| `ollama`  | Embeddings et LLM          | 11434     |
| `vllm`    | Serveur LLM alternatif (CPU, Qwen3-0.6B) | 5001 |

Téléchargez ensuite les modèles Ollama :

```bash
docker exec ollama ollama pull qwen3:0.6b
docker exec ollama ollama pull qwen3-embedding:0.6b
```

La documentation interactive est disponible sur <http://localhost:8000/docs>.

> Le dossier `rag/app/` est monté en volume et uvicorn tourne avec `--reload` : les modifications du code sont prises en compte à chaud.

## API

### `POST /upload`
Ingère un document (multipart).

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf;type=application/pdf" \
  -F 'metadatas={"source": "manuel", "source_id": "doc-1", "tags": ["energie"]}'
```

### `POST /explain`
Pose une question : récupère les `top_k` chunks pertinents, les rerank, puis génère une réponse.

```bash
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"query": "Quelle est la capacité de la centrale de Marville ?", "top_k": 5}'
```

### `POST /sources`
Recherche dans la base de connaissances.

```json
{
  "semantic": ["centrale solaire"],
  "contains": "mégawatts",
  "metadatas": {"tags": "energy"},
  "rerank": true,
  "top_k": 5
}
```

### `GET /sources/{source_id}`
Récupère une source par son identifiant.

### `POST /migrate`
Copie les données d'une collection vers celle d'un autre modèle d'embedding (`BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B`, `google/embeddinggemma-2`).

```json
{"old_model": "Qwen/Qwen3-Embedding-0.6B", "new_model": "BAAI/bge-m3"}
```

## Configuration

Les principaux paramètres sont dans `app/settings.py` :

| Paramètre | Description | Défaut |
|-----------|-------------|--------|
| `MODEL_PROFILE` | Variable d'env. : `qwen`, `baai` ou `gemma`. Fixe ensemble le tokenizer/modèle Chroma et les modèles Ollama | `qwen` |
| `CHUNK_SIZE` | Taille des chunks (en tokens) | `256` |
| `RERANK_ENABLED` | Active le reranking (variable d'env. `RERANK_ENABLED`) | `true` |
| `CHROMA_HOST` / `CHROMA_PORT` | Accès à ChromaDB | `chroma.web.lan` / `8000` |
| `LLM_HOST` / `LLM_PORT` | Accès à Ollama | `ollama.web.lan` / `11434` |

Chaque modèle d'embedding dispose de sa propre collection Chroma (`knowledge_base_<modèle>`) ; changer de modèle nécessite donc une migration ou une ré-ingestion.

## Développement local

```bash
cd rag
uv sync            # installe les dépendances (dont le groupe dev)
uv run pytest      # lance les tests
```

Les tests nécessitent que ChromaDB et Ollama soient accessibles. Pour désactiver le reranker pendant les tests :

```bash
RERANK_ENABLED=false uv run pytest
```

Les tests de retrieval et de génération utilisent DeepEval (métriques *Contextual Relevancy*, *Contextual Recall*, etc.) avec un jeu de questions dans `app/tests/rag_question_dataset.py`.

## Stack technique

FastAPI · ChromaDB · Ollama / vLLM · sentence-transformers · LangChain Text Splitters · pypdf · python-docx · DeepEval · uv · Docker
