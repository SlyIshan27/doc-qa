# Document Q&A: Retrieval Pipeline

A retrieval system for question answering over a PDF, built with sentence-transformers.
Every result carries its source file and page number, so answers can be cited.

## How it works
1. `ingest.py` reads a PDF and splits each page into ~150-word chunks (30-word overlap,
   fragments under 40 words dropped), saving file name and page number with each chunk.
2. Chunks are embedded with `all-MiniLM-L6-v2` and ranked by cosine similarity to the question.
3. The top candidates are re-scored by a cross-encoder reranker
   (`cross-encoder/ms-marco-MiniLM-L-6-v2`), and the best 3 are kept.

## Evaluation
- Corpus: first 150 pages of the Amazon S3 User Guide (369 chunks)
- Test set: 24 questions, each with a phrase that must appear in a correct chunk;
  several questions are deliberately worded differently from the source text
- Metric: hit rate at top-3 (a correct chunk is among the 3 returned)

| Method | Hit rate @ top-3 |
|---|---|
| Vector search only | 16/24 (67%) |
| + Reranking (10 candidates) | 22/24 (92%) |
| + Reranking (30 candidates) | 23/24 (96%) |

Widening the candidate pool from 10 to 30 fixed one more question but made each run
about 3x slower.

## Limitations
- Small test set; pass/fail uses exact phrase matching, which can undercount correct
  answers that are worded differently.
- Only the first 150 pages were ingested.
- Answer generation with an LLM is not included yet.

## Next
Answer generation with citations, an agent loop with tool calling, a React frontend,
and AWS deployment with CI/CD.