"""
Pipeline RAG avec LangChain LCEL + HuggingFace Inference API.

Architecture :
  Retrieval  : Sentence-BERT + FAISS (SemanticSearchEngine)
  Prompt     : LangChain PromptTemplate
  Génération : HuggingFace Inference API (Qwen2.5-7B-Instruct) via RunnableLambda
  Chain      : LangChain LCEL (RunnablePassthrough | PromptTemplate | LLM | StrOutputParser)

Backends disponibles :
  1. HuggingFace API  — Qwen2.5-7B-Instruct  (recommandé, gratuit, HF_TOKEN requis)
  2. Groq API         — llama3-8b-instruct    (alternatif, gratuit, GROQ_API_KEY requis)
  3. Flan-T5 local    — flan-t5-base          (fallback, CPU, qualité limitée)
"""

from __future__ import annotations

import os
import re

# LangChain LCEL
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from src.embedder import SemanticSearchEngine


# ──────────────────────────────────────────────────────────────────────────────
# Prompt Templates LangChain
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a technical procurement assistant for an industrial supply chain. "
    "Answer questions based ONLY on the provided catalog entries. "
    "Be specific: mention product names, suppliers, and key specs. "
    "If no matching product is found, say so clearly."
)

RAG_PROMPT_TEMPLATE = PromptTemplate.from_template(
    "You are a technical procurement assistant.\n"
    "Answer the request using ONLY the catalog entries below.\n"
    "Be specific: mention product names, suppliers and relevant specs.\n\n"
    "CATALOG ENTRIES:\n{context}\n\n"
    "REQUEST: {question}\n\n"
    "ANSWER:"
)

NO_RAG_PROMPT_TEMPLATE = PromptTemplate.from_template(
    "You are a procurement assistant. "
    "Answer this question about industrial products: {question}"
)


def _format_docs(docs: list[dict], max_desc_chars: int = 150) -> str:
    """Formate les documents récupérés en contexte lisible pour le LLM."""
    lines = []
    for i, doc in enumerate(docs, 1):
        desc = doc.get("description", "")[:max_desc_chars]
        lines.append(
            f"[{i}] Name     : {doc.get('name')}\n"
            f"    Category : {doc.get('category')} | Supplier: {doc.get('supplier')}\n"
            f"    Price    : {doc.get('price_range')} | Lead time: {doc.get('lead_time_days')} days\n"
            f"    Details  : {desc}"
        )
    return "\n\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Backends LLM
# ──────────────────────────────────────────────────────────────────────────────

class HuggingFaceAPIBackend:
    """
    LLM via HuggingFace Serverless Inference API.
    Modèle : Qwen/Qwen2.5-7B-Instruct (7B params, gratuit).
    Aucun téléchargement local — l'inférence tourne sur les serveurs HuggingFace.

    Prérequis
    ---------
    1. Compte gratuit sur https://huggingface.co
    2. Settings → Access Tokens → New token (rôle Read)
    3. Définir HF_TOKEN dans .env ou variable d'environnement
    """

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct") -> None:
        try:
            from huggingface_hub import InferenceClient
        except ImportError:
            raise ImportError("pip install huggingface_hub")

        token = self._get_token()
        self._client = InferenceClient(model=model, token=token)
        self._model  = model
        print(f"[LLM] HuggingFace API : {model}")

    def generate(self, prompt: str) -> str:
        response = self._client.chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=400,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _get_token() -> str:
        """Lit HF_TOKEN depuis l'env, le fichier .env, ou le demande à l'utilisateur."""
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if token:
            return token

        env_file = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", ".env")
        )
        if os.path.exists(env_file):
            with open(env_file) as f:
                for line in f:
                    m = re.match(r"HF_TOKEN\s*=\s*(.+)", line.strip())
                    if m:
                        token = m.group(1).strip().strip('"').strip("'")
                        if token:
                            os.environ["HF_TOKEN"] = token
                            print("[LLM] Token HF chargé depuis .env")
                            return token

        print("\n" + "=" * 60)
        print("  HF_TOKEN non trouvé.")
        print("  1. Va sur https://huggingface.co → Settings → Access Tokens")
        print("  2. Crée un token gratuit (rôle : Read)")
        print("=" * 60)
        token = input("  HF_TOKEN > ").strip().strip('"').strip("'")
        if not token:
            raise ValueError("Aucun token fourni.")

        save = input("  Sauvegarder dans .env ? (o/n) > ").strip().lower()
        if save in ("o", "oui", "y", "yes"):
            with open(env_file, "a") as f:
                f.write(f"\nHF_TOKEN={token}\n")
            print(f"  Sauvegardé dans {env_file}")

        os.environ["HF_TOKEN"] = token
        return token


class GroqBackend:
    """
    LLM via Groq API (llama3-8b-instruct). Gratuit sur https://console.groq.com.
    Prérequis : pip install groq  +  set GROQ_API_KEY=gsk_...
    """

    def __init__(self, model: str = "llama3-8b-8192") -> None:
        try:
            from groq import Groq
        except ImportError:
            raise ImportError("pip install groq")
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY non définie.")
        self._client = Groq(api_key=api_key)
        self._model  = model
        print(f"[LLM] Groq API : {model}")

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            model=self._model,
            temperature=0.1,
            max_tokens=400,
        )
        return response.choices[0].message.content.strip()


class FlanT5Backend:
    """
    LLM local flan-t5-base. Fallback sans API. Qualité limitée.
    """

    def __init__(self, model_name: str = "google/flan-t5-base") -> None:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        except ImportError:
            raise ImportError("pip install transformers torch")
        print(f"[LLM] Chargement {model_name} (fallback local)...")
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model     = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self._model.eval()
        self._torch = torch
        print(f"[LLM] {model_name} prêt (préférer --hf pour de meilleures réponses).")

    def generate(self, prompt: str) -> str:
        inputs = self._tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        )
        with self._torch.no_grad():
            outputs = self._model.generate(**inputs, max_new_tokens=150, do_sample=False)
        return self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline principal — LangChain LCEL
# ──────────────────────────────────────────────────────────────────────────────

class LLMRAGPipeline:
    """
    Pipeline RAG orchestré avec LangChain LCEL.

    Chain RAG :
        {"context": retriever, "question": RunnablePassthrough()}
        | RAG_PROMPT_TEMPLATE
        | LLM (HuggingFace API / Groq / Flan-T5)
        | StrOutputParser()

    Paramètres
    ----------
    engine   : SemanticSearchEngine — index FAISS déjà chargé
    k        : nb de documents récupérés
    use_hf   : HuggingFace Inference API (recommandé)
    use_groq : Groq API (alternatif)
    """

    def __init__(
        self,
        engine: SemanticSearchEngine,
        k: int = 4,
        use_hf: bool = False,
        use_groq: bool = False,
        llm_model: str = "google/flan-t5-base",
        hf_model: str = "Qwen/Qwen2.5-7B-Instruct",
    ) -> None:
        self.engine = engine
        self.k = k

        # 1. Chargement du backend LLM
        if use_hf:
            self._backend    = HuggingFaceAPIBackend(model=hf_model)
            self.backend_name = f"HuggingFace API ({hf_model})"
        elif use_groq and os.environ.get("GROQ_API_KEY"):
            self._backend    = GroqBackend()
            self.backend_name = "Groq (llama3-8b)"
        else:
            self._backend    = FlanT5Backend(model_name=llm_model)
            self.backend_name = llm_model

        # 2. Construction de la chain LangChain LCEL
        #    Retriever : query → docs formatés (via RunnableLambda)
        retriever = RunnableLambda(
            lambda q: _format_docs(self.engine.search(q, k=self.k))
        )

        #    LLM Runnable : PromptValue → réponse str
        llm_runnable = RunnableLambda(
            lambda prompt_val: self._backend.generate(prompt_val.to_string())
        )

        #    Chain complète (LCEL)
        self._rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | RAG_PROMPT_TEMPLATE
            | llm_runnable
            | StrOutputParser()
        )

        #    Chain sans RAG (pour la comparaison hallucination)
        self._no_rag_chain = (
            {"question": RunnablePassthrough()}
            | NO_RAG_PROMPT_TEMPLATE
            | llm_runnable
            | StrOutputParser()
        )

        print(f"[Pipeline] LangChain LCEL chain construite — backend : {self.backend_name}")

    # ──────────────────────────────────────────────────────────────────────
    # API publique
    # ──────────────────────────────────────────────────────────────────────

    def query(self, question: str, verbose: bool = True) -> dict:
        """Pipeline RAG complet via LangChain LCEL chain."""
        docs   = self.engine.search(question, k=self.k)
        answer = self._rag_chain.invoke(question)

        result = {"question": question, "retrieved_docs": docs, "answer": answer}
        if verbose:
            self._print_result(result)
        return result

    def query_without_rag(self, question: str, verbose: bool = True) -> dict:
        """LLM sans contexte — démontre les hallucinations."""
        answer = self._no_rag_chain.invoke(question)
        result = {"question": question, "retrieved_docs": [], "answer": answer}
        if verbose:
            print(f"\n[Sans RAG] Q: {question}")
            print(f"           A: {answer}")
        return result

    def compare(self, question: str) -> dict:
        """Compare LLM seul vs LLM + RAG sur la même question."""
        SEP = "=" * 70
        print(f"\n{SEP}")
        print(f"COMPARAISON : LLM seul vs LLM + RAG (LangChain LCEL)")
        print(f"Question    : {question}")
        print(SEP)

        print("\n--- SANS RAG (LLM seul, répond de mémoire) ---")
        r_no = self.query_without_rag(question, verbose=False)
        print(f"Réponse : {r_no['answer']}")

        print("\n--- AVEC RAG (LLM ancré sur le catalogue FAISS) ---")
        r_rag = self.query(question, verbose=False)
        print(f"Documents récupérés ({len(r_rag['retrieved_docs'])}) :")
        for i, d in enumerate(r_rag["retrieved_docs"], 1):
            print(
                f"  [{i}] {d['name']:<28} | score={d['cosine_score']:.3f}"
                f" | {d['supplier']}"
            )
        print(f"\nRéponse : {r_rag['answer']}")
        print(SEP)
        return {"without_rag": r_no, "with_rag": r_rag}

    @staticmethod
    def _print_result(result: dict) -> None:
        SEP = "-" * 70
        print(f"\n{SEP}")
        print(f"QUERY  : {result['question']}")
        print(SEP)
        if result["retrieved_docs"]:
            print("Documents récupérés :")
            for i, d in enumerate(result["retrieved_docs"], 1):
                print(
                    f"  [{i}] {d.get('name'):<28} | score={d.get('cosine_score', 0):.3f}"
                    f" | {d.get('supplier')}"
                )
        print(SEP)
        print(f"RÉPONSE LLM :\n  {result['answer']}")
        print(SEP)
