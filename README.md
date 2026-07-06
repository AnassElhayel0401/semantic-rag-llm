# RAG Pipeline with Real LLM — LangChain LCEL + HuggingFace API

> Built as part of NLP coursework at **CentraleSupélec**, exploring RAG as a solution to LLM hallucinations in supply chain and procurement contexts.

End-to-end **Retrieval-Augmented Generation** pipeline combining semantic search (Sentence-BERT + FAISS) with a real Large Language Model (Qwen2.5-7B via HuggingFace Inference API), orchestrated with **LangChain LCEL**.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│              LangChain LCEL Chain                        │
│                                                          │
│  {"context": retriever, "question": RunnablePassthrough} │
│      │                      │                           │
│      ▼                      ▼                           │
│  Sentence-BERT          Query passed                    │
│  + FAISS search         through                         │
│  (top-k docs)                │                          │
│      │                       │                          │
│      └──────────┬────────────┘                          │
│                 ▼                                        │
│         PromptTemplate                                   │
│    (context + question injected)                         │
│                 │                                        │
│                 ▼                                        │
│     HuggingFace API (Qwen2.5-7B)                        │
│     or Groq (llama3-8b) / Flan-T5 local                 │
│                 │                                        │
│                 ▼                                        │
│         StrOutputParser                                  │
└─────────────────────────────────────────────────────────┘
    │
    ▼
Free-form natural language answer
grounded on actual catalog data
```

---

## What is RAG and why does it matter?

**Without RAG**: an LLM answers from its training memory.  
For domain-specific data (product catalogs, supplier databases, BoM), this leads to **hallucinations** — the model invents products, prices, or specs that don't exist.

**With RAG**: before generating, the system retrieves relevant documents from the catalog using FAISS semantic search. The LLM then answers **only based on retrieved data** — grounded, verifiable, and accurate.

The `--compare` mode in this project demonstrates this directly:

```
QUERY: "What bearing do you have for high-speed applications?"

--- WITHOUT RAG (LLM from memory) ---
Answer: "Ball bearings and cylindrical roller bearings are typically used
         for high-speed applications. Hybrid ceramic bearings offer..."
         → generic textbook answer, not from our catalog

--- WITH RAG (LLM + FAISS retrieval) ---
Retrieved: [1] Item-0241 (mechanical) | score=0.557 | Lapp Group
           [2] Item-0009 (mechanical) | score=0.546 | Bosch Rexroth AG
Answer: "None of the catalog entries are specifically marketed for
         high-speed use. Item-0241 from Lapp Group is the closest match —
         a stainless steel bearing for high-cycle industrial applications."
         → honest, grounded, based on actual catalog content
```

---

## LLM Backends

### Recommended: HuggingFace Inference API — `Qwen2.5-7B-Instruct`
- 7 billion parameters, no local download
- Inference runs on HuggingFace servers
- Free with a HuggingFace account

```bash
# 1. Create free account at https://huggingface.co
# 2. Settings → Access Tokens → New token (Read)
# 3. Save token in .env file:
echo HF_TOKEN=hf_your_token > .env
python demo.py --hf
```

### Alternative: Groq API — `llama3-8b-instruct`
```bash
# Free account at https://console.groq.com
set GROQ_API_KEY=gsk_your_key
python demo.py --groq
```

### Fallback: `google/flan-t5-base` (local, no API key)
```bash
python demo.py   # runs locally, ~250 MB download
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
# Full demo: RAG queries + hallucination comparison
python demo.py --hf

# Interactive mode: type your own questions
python demo.py --hf --interactive

# Only hallucination comparison (LLM alone vs LLM + RAG)
python demo.py --hf --compare

# Force rebuild FAISS index
python demo.py --hf --build
```

---

## Project Structure

```
semantic-rag-llm/
├── README.md
├── requirements.txt
├── generate_corpus.py          # Synthetic corpus (~800 industrial product descriptions)
├── demo.py                     # Demo: RAG queries + hallucination comparison + interactive mode
├── src/
│   ├── embedder.py             # Sentence-BERT (MiniLM-L6-v2) + FAISS index
│   └── llm_rag_pipeline.py     # LangChain LCEL chain + LLM backends (HF API / Groq / Flan-T5)
├── data/
│   └── catalog.json            # Generated corpus (auto-created on first run)
└── index/
    └── faiss_store/            # FAISS index (auto-created on first run)
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector store | `faiss-cpu` (IndexFlatIP, cosine similarity) |
| Chain orchestration | `langchain-core` LCEL |
| LLM (recommended) | HuggingFace Inference API — Qwen2.5-7B-Instruct |
| LLM (alternative) | Groq API — llama3-8b-instruct |
| LLM (local fallback) | `transformers` — google/flan-t5-base |

---

## Author

**EL HAYEL Anass** — CentraleSupélec  
[linkedin.com/in/anass-el-hayel011104](https://www.linkedin.com/in/anass-el-hayel011104)
