# Reranking

Vector similarity is a coarse first pass. A **reranker** — a cross-encoder or a
provider rerank endpoint (Cohere, Voyage, Jina) — reorders the recalled
memories by true relevance to the query, which is more accurate than cosine
similarity alone.

```go
mgr := memoryrails.NewManager(embedder, store,
    memoryrails.WithReranker(myReranker, memoryrails.WithRerankOverFetch(4)),
)

results, _ := mgr.Recall(ctx, "what monitor does the user have?",
    memoryrails.RecallOptions{Limit: 3})
```

```go
type Reranker interface {
    Rerank(ctx context.Context, query string, results []SearchResult) ([]SearchResult, error)
}
```

MemoryRails does not call a reranker itself; you implement the interface over
whatever model you use. It receives the results in similarity order and returns
them reordered, and may drop results or rewrite each result's `Similarity` to
the rerank score.

## How it works

When a reranker is set, `Recall`:

1. **Over-fetches** — asks the store for `Limit × overFetch` candidates
   (default 4×), so a relevant memory the vector search ranked just outside the
   limit can still be promoted.
2. Reranks them with your `Reranker`, whose **returned order is
   authoritative** — the results are never re-sorted afterward, so an
   order-only reranker (one that reorders without touching `Similarity`) is
   respected.
3. Applies the [scorer](scoring.md) on top, if one is set: it rewrites each
   result's `Similarity` but does not reorder, so the reranker's ranking stands.
4. Keeps the top `Limit`.

Without a reranker, `Recall` is unchanged: it fetches exactly `Limit` and keeps
the store's order.
