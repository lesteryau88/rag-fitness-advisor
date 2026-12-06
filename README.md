# RAG Fitness Advisor

A Retrieval-Augmented Generation (RAG) knowledge assistant that answers fitness and nutrition questions for **busy working adults** with limited time for workouts and meal planning. Answers come only from a custom knowledge base and include their sources. When the assistant isn't confident, it says so instead of guessing.

TripleTen AI/ML Engineering program: final project for the RAG chapter.

## How it works

```
Question → embed (all-MiniLM-L6-v2) → retrieve top 3 chunks (ChromaDB)
         → extractive QA (DistilBERT, SQuAD) → confidence ≥ 0.3 ?
              yes → answer + confidence + sources
              no  → "I couldn't find a confident answer" fallback
```

- **Knowledge base:** 8 self-written documents (~1,270 words): home workouts, nutrition strategies, short gym sessions, fitting fitness into a schedule, macronutrients, stress and recovery, progressive overload, hydration and supplements
- **Chunking:** sentence-aware splitting at 400 characters with 50 characters of overlap, with the source title prepended to each chunk → 31 chunks
- **Vector store:** ChromaDB with Sentence Transformers embeddings
- **Answering:** `distilbert-base-cased-distilled-squad` extracts the answer span from retrieved chunks; a `RAGAssistant` class handles retrieval, confidence thresholding and source attribution

## Results

Tested on 15 questions across four categories:

| Category | Confident answers | Avg. confidence |
|---|---|---|
| Simple facts | 2 / 5 | 31.5% |
| Detailed explanations | 1 / 5 | 24.8% |
| Comparison / complex | 1 / 2 | 45.1% |
| Out-of-scope edge cases | 0 / 3 (correctly declined) | 0.0% |
| **Overall** | **4 / 15 (26.7%)** | **24.8%** |

**What worked:** direct factual questions whose answer sits in one chunk (e.g. "Which macronutrient is vital for muscle repair?" → *Protein*, 97.6% confidence), reliable refusal of off-topic questions, and source attribution.

**What didn't:** the extractive QA model can only copy a short span from a single chunk, so it can't synthesize across chunks or summarize. Many in-scope questions fell below the confidence threshold even when the right chunks were retrieved, so the bottleneck is the answer generator rather than retrieval.

## Next steps

- Replace the extractive QA model with a generative model (e.g. Flan-T5 or an LLM API) that can combine retrieved chunks into a full answer, then re-run the same 15-question suite to compare
- Expand the knowledge base and try hierarchical or semantic chunking
- Add retrieval metrics (e.g. hit rate) to evaluate retrieval separately from answering

## Run it

Built in Google Colab (runs on CPU).

```bash
pip install -r requirements.txt
jupyter notebook RAG_Fitness_Advisor.ipynb
```

The knowledge base is defined inside the notebook, so no external data is needed.
