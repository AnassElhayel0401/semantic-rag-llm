"""
Demo : RAG avec LLM réel (Flan-T5 / Groq).

Ce projet démontre la différence entre :
  - Un LLM seul (sans contexte) → peut halluciner
  - Un LLM + RAG (avec contexte FAISS) → ancré sur des données réelles

Usage :
    python demo.py                    # demo complète (comparaison)
    python demo.py --build            # force reconstruction index FAISS
    python demo.py --compare          # comparaison RAG vs sans RAG
    python demo.py --groq             # utilise Groq API (GROQ_API_KEY requis)
    python demo.py --model large      # utilise flan-t5-large (meilleure qualité)
"""

import argparse
import json
import sys
import io
from pathlib import Path

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from generate_corpus import generate_corpus
from src.embedder import SemanticSearchEngine
from src.llm_rag_pipeline import LLMRAGPipeline

# ── Chemins ────────────────────────────────────────────────────────────────
CORPUS_PATH = Path("data/catalog.json")
INDEX_PATH  = Path("index/faiss_store")

SEP        = "-" * 70
SEP_DOUBLE = "=" * 70

# ── Requêtes de démonstration ──────────────────────────────────────────────
DEMO_QUERIES = [
    "I need a temperature sensor for an industrial system operating at -40°C",
    "What anti-static packaging is available for sensitive electronic components?",
    "Find a stainless steel bearing suitable for high-speed rotation",
    "I'm looking for a biodegradable industrial degreaser REACH compliant",
]

COMPARE_QUERIES = [
    "What temperature sensors do you have for extreme cold environments?",
    "Is there any PEEK plastic part available for chemical environments?",
]


# ── Corpus & Index ──────────────────────────────────────────────────────────

def load_or_generate_corpus() -> list[dict]:
    if CORPUS_PATH.exists():
        with open(CORPUS_PATH, encoding="utf-8") as f:
            corpus = json.load(f)
        print(f"[Demo] Corpus charge : {len(corpus)} entrees depuis {CORPUS_PATH}")
    else:
        print("[Demo] Generation du corpus (~800 descriptions)...")
        corpus = generate_corpus(800)
        CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CORPUS_PATH, "w", encoding="utf-8") as f:
            json.dump(corpus, f, ensure_ascii=False, indent=2)
        print(f"[Demo] Corpus sauvegarde : {len(corpus)} entrees")
    return corpus


def build_or_load_engine(corpus: list[dict], force_rebuild: bool = False) -> SemanticSearchEngine:
    engine = SemanticSearchEngine()
    if not force_rebuild and (INDEX_PATH / "faiss.index").exists():
        engine.load(str(INDEX_PATH))
    else:
        print("[Demo] Construction de l'index FAISS...")
        engine.build_index(corpus, text_field="description")
        engine.save(str(INDEX_PATH))
    return engine


# ── Modules demo ───────────────────────────────────────────────────────────

def run_rag_queries(pipeline: LLMRAGPipeline) -> None:
    print(f"\n{SEP_DOUBLE}")
    print("  MODULE 1 — PIPELINE RAG AVEC LLM REEL")
    print(f"  Backend : {pipeline.backend_name}")
    print(SEP_DOUBLE)
    print("  Le LLM genere une reponse LIBRE ancree sur le catalogue recupere.")
    print(SEP_DOUBLE)

    for query in DEMO_QUERIES:
        pipeline.query(query, verbose=True)


def run_comparison(pipeline: LLMRAGPipeline) -> None:
    print(f"\n{SEP_DOUBLE}")
    print("  MODULE 2 — COMPARAISON : LLM seul vs LLM + RAG")
    print(SEP_DOUBLE)
    print("  OBJECTIF : montrer que RAG elimine les hallucinations.")
    print("  - Sans RAG : le LLM repond depuis sa memoire d'entrainement")
    print("               (reponse generique ou incorrecte pour ce catalogue)")
    print("  - Avec RAG : le LLM se base sur les vrais documents recuperes")
    print("               (reponse precise, ancree, verifiable)")
    print(SEP_DOUBLE)

    for query in COMPARE_QUERIES:
        pipeline.compare(query)


# ── Mode interactif ────────────────────────────────────────────────────────

def run_interactive(pipeline: LLMRAGPipeline) -> None:
    """Mode chat : l'utilisateur tape ses propres questions."""
    print(f"\n{SEP_DOUBLE}")
    print("  MODE INTERACTIF")
    print(f"  Backend : {pipeline.backend_name}")
    print("  Tape ta question en anglais sur les produits du catalogue.")
    print("  Commandes : 'quit' pour quitter | 'compare' pour voir sans/avec RAG")
    print(SEP_DOUBLE)

    while True:
        try:
            print()
            question = input("  Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Demo] Fin du mode interactif.")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("[Demo] Au revoir !")
            break

        if question.lower() == "compare":
            question = input("  Question a comparer > ").strip()
            if question:
                pipeline.compare(question)
        else:
            pipeline.query(question, verbose=True)


# ── Point d'entree ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Demo RAG avec vrai LLM : Flan-T5 (local) ou Groq API"
    )
    parser.add_argument("--build",       action="store_true", help="Force rebuild FAISS index")
    parser.add_argument("--compare",     action="store_true", help="Comparaison RAG vs sans RAG")
    parser.add_argument("--interactive", action="store_true", help="Mode chat interactif")
    parser.add_argument("--hf",          action="store_true", help="HuggingFace API (HF_TOKEN requis)")
    parser.add_argument("--groq",        action="store_true", help="Groq API (GROQ_API_KEY requis)")
    parser.add_argument(
        "--model",
        choices=["base", "large"],
        default="base",
        help="Taille flan-t5 si pas d'API : base (~250Mo) ou large (~770Mo)"
    )
    args = parser.parse_args()

    print(SEP_DOUBLE)
    print("  RAG Pipeline avec LLM reel")
    print("  Sentence-BERT (MiniLM-L6-v2) | FAISS | HuggingFace API / Groq / Flan-T5")
    print(SEP_DOUBLE)

    # 1. Corpus + Index
    corpus = load_or_generate_corpus()
    engine = build_or_load_engine(corpus, force_rebuild=args.build)

    # 2. Chargement LLM
    model_name = f"google/flan-t5-{args.model}"
    pipeline = LLMRAGPipeline(
        engine=engine,
        k=4,
        use_hf=args.hf,
        use_groq=args.groq,
        llm_model=model_name,
    )

    # 3. Mode choisi
    if args.interactive:
        run_interactive(pipeline)
    elif args.compare:
        run_comparison(pipeline)
    else:
        run_rag_queries(pipeline)
        run_comparison(pipeline)
        print(f"\n[Tip] Lance `python demo.py --interactive` pour taper tes propres questions.")

    print(f"\n{SEP_DOUBLE}")
    print("  Pipeline termine.")
    print(f"  Backend LLM utilise : {pipeline.backend_name}")
    if not args.hf and not args.groq:
        print("  [Tip] Lance avec --hf (apres set HF_TOKEN=hf_...) pour de vraies reponses.")
    print(SEP_DOUBLE)


if __name__ == "__main__":
    main()
