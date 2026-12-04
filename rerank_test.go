package memoryrails

import (
	"context"
	"testing"
)

// queryMatchReranker moves the result whose content equals the query to the
// front, as a real reranker reorders by relevance. It leaves Similarity alone,
// so the test also covers an order-only reranker (whose order must be kept).
type queryMatchReranker struct{}

func (queryMatchReranker) Rerank(_ context.Context, query string, results []SearchResult) ([]SearchResult, error) {
	reordered := make([]SearchResult, 0, len(results))
	for _, r := range results {
		if r.Memory.Content == query {
			reordered = append(reordered, r)
		}
	}
	for _, r := range results {
		if r.Memory.Content != query {
			reordered = append(reordered, r)
		}
	}
	return reordered, nil
}

func TestRerankerReordersAndOverFetches(t *testing.T) {
	store := newRecordingStore()
	// Vector order puts the real answer ("C") last.
	store.searchReturns = []SearchResult{
		{Memory: &Memory{ID: "a", Content: "A"}, Similarity: 0.9},
		{Memory: &Memory{ID: "b", Content: "B"}, Similarity: 0.8},
		{Memory: &Memory{ID: "c", Content: "C"}, Similarity: 0.6},
	}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithReranker(queryMatchReranker{}, WithRerankOverFetch(5)))

	results, err := mgr.Recall(context.Background(), "C", RecallOptions{Limit: 1, Threshold: 0.1})
	if err != nil {
		t.Fatalf("Recall: %v", err)
	}
	if store.lastSearch.Limit != 5 {
		t.Errorf("expected over-fetch of 5 (limit 1 * 5), store saw %d", store.lastSearch.Limit)
	}
	if len(results) != 1 || results[0].Memory.ID != "c" {
		t.Fatalf("reranker should promote C to the top-1, got %+v", results)
	}
}

func TestNoRerankerKeepsStoreOrder(t *testing.T) {
	store := newRecordingStore()
	store.searchReturns = []SearchResult{
		{Memory: &Memory{ID: "a", Content: "A"}, Similarity: 0.9},
		{Memory: &Memory{ID: "b", Content: "B"}, Similarity: 0.8},
	}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store)
	results, err := mgr.Recall(context.Background(), "q", RecallOptions{Limit: 5, Threshold: 0.1})
	if err != nil {
		t.Fatalf("Recall: %v", err)
	}
	if store.lastSearch.Limit != 5 {
		t.Errorf("without a reranker the fetch should equal the limit, got %d", store.lastSearch.Limit)
	}
	if len(results) != 2 || results[0].Memory.ID != "a" {
		t.Errorf("store order should be preserved: %+v", results)
	}
}
