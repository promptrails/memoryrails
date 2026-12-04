package memoryrails

import "context"

// Reranker reorders recall results by relevance to the query, typically with a
// cross-encoder or a provider rerank endpoint (Cohere, Voyage, Jina) that is
// more accurate than the vector similarity the store returns. MemoryRails does
// not call one itself; a Reranker is where you plug one in.
//
// It receives the results in similarity order and returns them reordered, and
// may drop results or rewrite each result's Similarity to the rerank score.
type Reranker interface {
	Rerank(ctx context.Context, query string, results []SearchResult) ([]SearchResult, error)
}

// rerankConfig tunes how many candidates are fetched before reranking.
type rerankConfig struct {
	overFetch int
}

// RerankerOption configures [WithReranker].
type RerankerOption func(*rerankConfig)

// WithRerankOverFetch sets how many times the recall limit to fetch from the
// store before reranking, so the reranker can promote a relevant result the
// vector search ranked just outside the limit. Default: 4 (clamped to >= 1).
func WithRerankOverFetch(factor int) RerankerOption {
	return func(c *rerankConfig) { c.overFetch = factor }
}
