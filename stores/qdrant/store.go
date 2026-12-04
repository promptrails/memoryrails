package qdrant

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/promptrails/memoryrails"
)

// statusError carries an HTTP status from a Qdrant API error, so callers can
// distinguish a 404 (not found) from a real failure.
type statusError struct {
	code int
	body string
}

func (e *statusError) Error() string {
	return fmt.Sprintf("qdrant store: API error (status %d): %s", e.code, e.body)
}

// Store implements memoryrails.Store using Qdrant's REST API.
type Store struct {
	baseURL    string
	collection string
	client     *http.Client
	apiKey     string
}

// Option configures the store.
type Option func(*Store)

// WithAPIKey sets authentication for Qdrant Cloud.
func WithAPIKey(key string) Option {
	return func(s *Store) { s.apiKey = key }
}

// WithHTTPClient sets a custom HTTP client.
func WithHTTPClient(client *http.Client) Option {
	return func(s *Store) { s.client = client }
}

// New creates a new Qdrant store.
// baseURL is the Qdrant server (e.g., "http://localhost:6333").
// collection is the collection name to use.
func New(baseURL, collection string, dims int, opts ...Option) (*Store, error) {
	s := &Store{
		baseURL:    baseURL,
		collection: collection,
		client:     &http.Client{Timeout: 30 * time.Second},
	}
	for _, opt := range opts {
		opt(s)
	}

	// Create collection if not exists
	if err := s.ensureCollection(dims); err != nil {
		return nil, err
	}

	return s, nil
}

func (s *Store) Put(ctx context.Context, mem *memoryrails.Memory) error {
	payload := map[string]interface{}{
		"original_id":      mem.ID,
		"content":          mem.Content,
		"type":             string(mem.Type),
		"importance":       mem.Importance,
		"access_count":     mem.AccessCount,
		"last_accessed_at": mem.LastAccessedAt.Format(time.RFC3339),
		"created_at":       mem.CreatedAt.Format(time.RFC3339),
		"updated_at":       mem.UpdatedAt.Format(time.RFC3339),
	}
	if mem.Metadata != nil {
		for k, v := range mem.Metadata {
			payload["meta_"+k] = v
		}
	}

	body := map[string]interface{}{
		"points": []map[string]interface{}{
			{
				"id":      toUUID(mem.ID),
				"vector":  mem.Embedding,
				"payload": payload,
			},
		},
	}

	_, err := s.request(ctx, http.MethodPut,
		fmt.Sprintf("/collections/%s/points", s.collection), body)
	return err
}

func (s *Store) Get(ctx context.Context, id string) (*memoryrails.Memory, error) {
	resp, err := s.request(ctx, http.MethodGet,
		fmt.Sprintf("/collections/%s/points/%s", s.collection, toUUID(id)), nil)
	if err != nil {
		// A missing point is not found, not a failure (Store.Get contract).
		var se *statusError
		if errors.As(err, &se) && se.code == http.StatusNotFound {
			return nil, nil
		}
		return nil, err
	}

	var result struct {
		Result struct {
			ID      string                 `json:"id"`
			Vector  []float32              `json:"vector"`
			Payload map[string]interface{} `json:"payload"`
		} `json:"result"`
	}
	if err := json.Unmarshal(resp, &result); err != nil {
		return nil, fmt.Errorf("qdrant store: parse error: %w", err)
	}

	return payloadToMemory(result.Result.ID, result.Result.Vector, result.Result.Payload), nil
}

func (s *Store) Search(ctx context.Context, embedding []float32, opts memoryrails.SearchOptions) ([]memoryrails.SearchResult, error) {
	limit := opts.Limit
	if limit <= 0 {
		limit = 10
	}
	threshold := opts.Threshold
	if threshold <= 0 {
		threshold = 0.5
	}

	must, residual := qdrantFilter(opts.Type, opts.Metadata)

	// Without structured (Go-side) filters, one fetch of `limit` suffices.
	if len(residual) == 0 {
		raw, err := s.searchRaw(ctx, embedding, threshold, limit, must)
		if err != nil {
			return nil, err
		}
		return s.applyResidual(raw, nil, limit), nil
	}

	// With residual filters, escalate the fetch until enough results pass the
	// Go-side filter or the search is exhausted — a fixed over-fetch can hide a
	// qualifying result behind higher-ranked non-matches.
	const maxFetch = 10000
	for fetch := limit * 4; ; fetch *= 4 {
		if fetch > maxFetch {
			fetch = maxFetch
		}
		raw, err := s.searchRaw(ctx, embedding, threshold, fetch, must)
		if err != nil {
			return nil, err
		}
		results := s.applyResidual(raw, residual, limit)
		if len(results) >= limit || len(raw) < fetch || fetch == maxFetch {
			return results, nil
		}
	}
}

// searchRaw runs one vector search and returns every hit (unfiltered).
func (s *Store) searchRaw(ctx context.Context, embedding []float32, threshold float64, limit int, must []map[string]interface{}) ([]memoryrails.SearchResult, error) {
	body := map[string]interface{}{
		"vector":          embedding,
		"limit":           limit,
		"score_threshold": threshold,
		"with_payload":    true,
		"with_vector":     true,
	}
	if len(must) > 0 {
		body["filter"] = map[string]interface{}{"must": must}
	}

	resp, err := s.request(ctx, http.MethodPost,
		fmt.Sprintf("/collections/%s/points/search", s.collection), body)
	if err != nil {
		return nil, err
	}

	var result struct {
		Result []struct {
			ID      string                 `json:"id"`
			Score   float64                `json:"score"`
			Vector  []float32              `json:"vector"`
			Payload map[string]interface{} `json:"payload"`
		} `json:"result"`
	}
	if err := json.Unmarshal(resp, &result); err != nil {
		return nil, fmt.Errorf("qdrant store: parse error: %w", err)
	}

	results := make([]memoryrails.SearchResult, len(result.Result))
	for i, r := range result.Result {
		results[i] = memoryrails.SearchResult{
			Memory:     payloadToMemory(r.ID, r.Vector, r.Payload),
			Similarity: r.Score,
		}
	}
	return results, nil
}

// applyResidual keeps results matching the residual Go-side filter, up to limit.
func (s *Store) applyResidual(raw []memoryrails.SearchResult, residual map[string]any, limit int) []memoryrails.SearchResult {
	out := make([]memoryrails.SearchResult, 0, min(len(raw), limit))
	for _, r := range raw {
		if len(residual) > 0 && !matchResidual(r.Memory.Metadata, residual) {
			continue
		}
		out = append(out, r)
		if len(out) >= limit {
			break
		}
	}
	return out
}

func (s *Store) List(ctx context.Context, opts memoryrails.ListOptions) ([]*memoryrails.Memory, error) {
	limit := opts.Limit
	if limit <= 0 {
		limit = 50
	}

	body := map[string]interface{}{
		"limit":        limit,
		"offset":       opts.Offset,
		"with_payload": true,
		"with_vector":  true,
	}

	if opts.Type != "" {
		body["filter"] = map[string]interface{}{
			"must": []map[string]interface{}{
				{"key": "type", "match": map[string]string{"value": string(opts.Type)}},
			},
		}
	}

	resp, err := s.request(ctx, http.MethodPost,
		fmt.Sprintf("/collections/%s/points/scroll", s.collection), body)
	if err != nil {
		return nil, err
	}

	var result struct {
		Result struct {
			Points []struct {
				ID      string                 `json:"id"`
				Vector  []float32              `json:"vector"`
				Payload map[string]interface{} `json:"payload"`
			} `json:"points"`
		} `json:"result"`
	}
	if err := json.Unmarshal(resp, &result); err != nil {
		return nil, fmt.Errorf("qdrant store: parse error: %w", err)
	}

	memories := make([]*memoryrails.Memory, len(result.Result.Points))
	for i, p := range result.Result.Points {
		memories[i] = payloadToMemory(p.ID, p.Vector, p.Payload)
	}

	return memories, nil
}

var _ memoryrails.Scroller = (*Store)(nil)

// Scroll traverses every point with Qdrant's cursor (next_page_offset), which is
// the correct way to page a Qdrant collection — its scroll offset is a point ID,
// not a row count, so numeric-offset paging repeats the first page. It is what
// eviction uses to see the whole collection.
func (s *Store) Scroll(ctx context.Context, cursor string, limit int, memType memoryrails.MemoryType) ([]*memoryrails.Memory, string, error) {
	if limit <= 0 {
		limit = 50
	}
	body := map[string]interface{}{
		"limit":        limit,
		"with_payload": true,
		"with_vector":  true,
	}
	if cursor != "" {
		body["offset"] = cursor
	}
	if memType != "" {
		body["filter"] = map[string]interface{}{
			"must": []map[string]interface{}{
				{"key": "type", "match": map[string]interface{}{"value": string(memType)}},
			},
		}
	}

	resp, err := s.request(ctx, http.MethodPost,
		fmt.Sprintf("/collections/%s/points/scroll", s.collection), body)
	if err != nil {
		return nil, "", err
	}

	var result struct {
		Result struct {
			Points []struct {
				ID      string                 `json:"id"`
				Vector  []float32              `json:"vector"`
				Payload map[string]interface{} `json:"payload"`
			} `json:"points"`
			NextPageOffset json.RawMessage `json:"next_page_offset"`
		} `json:"result"`
	}
	if err := json.Unmarshal(resp, &result); err != nil {
		return nil, "", fmt.Errorf("qdrant store: parse error: %w", err)
	}

	memories := make([]*memoryrails.Memory, len(result.Result.Points))
	for i, p := range result.Result.Points {
		memories[i] = payloadToMemory(p.ID, p.Vector, p.Payload)
	}

	next := ""
	if raw := result.Result.NextPageOffset; len(raw) > 0 && string(raw) != "null" {
		// A point ID: a quoted string (our UUIDs) or a bare number.
		var sid string
		if json.Unmarshal(raw, &sid) == nil {
			next = sid
		} else {
			next = string(raw)
		}
	}
	return memories, next, nil
}

func (s *Store) Delete(ctx context.Context, id string) error {
	body := map[string]interface{}{
		"points": []string{toUUID(id)},
	}
	_, err := s.request(ctx, http.MethodPost,
		fmt.Sprintf("/collections/%s/points/delete", s.collection), body)
	return err
}

// Close is a no-op for the REST-based client.
func (s *Store) Close() error { return nil }

func (s *Store) ensureCollection(dims int) error {
	body := map[string]interface{}{
		"vectors": map[string]interface{}{
			"size":     dims,
			"distance": "Cosine",
		},
	}
	// Ignore error if collection already exists
	_, _ = s.request(context.Background(), http.MethodPut,
		fmt.Sprintf("/collections/%s", s.collection), body)
	return nil
}

func (s *Store) request(ctx context.Context, method, path string, body interface{}) ([]byte, error) {
	var reqBody io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return nil, fmt.Errorf("qdrant store: marshal error: %w", err)
		}
		reqBody = bytes.NewReader(data)
	}

	req, err := http.NewRequestWithContext(ctx, method, s.baseURL+path, reqBody)
	if err != nil {
		return nil, fmt.Errorf("qdrant store: request error: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if s.apiKey != "" {
		req.Header.Set("api-key", s.apiKey)
	}

	resp, err := s.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("qdrant store: request failed: %w", err)
	}
	defer resp.Body.Close()

	respBody, _ := io.ReadAll(resp.Body)

	if resp.StatusCode >= 400 {
		return nil, &statusError{code: resp.StatusCode, body: string(respBody)}
	}

	return respBody, nil
}

// toUUID generates a deterministic UUID v5 from a string ID using SHA-256.
func toUUID(id string) string {
	h := sha256.Sum256([]byte(id))
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		h[0:4], h[4:6], h[6:8], h[8:10], h[10:16])
}

// qdrantFilter splits a type and metadata filter into Qdrant "must" conditions
// (for values Qdrant can match natively) and a residual metadata map for values
// it cannot express — nested maps or slices — which the caller filters in Go.
// Metadata is stored under "meta_"-prefixed payload keys (see Put).
func qdrantFilter(memType memoryrails.MemoryType, metadata map[string]any) (must []map[string]interface{}, residual map[string]any) {
	if memType != "" {
		must = append(must, map[string]interface{}{
			"key": "type", "match": map[string]interface{}{"value": string(memType)},
		})
	}
	for k, v := range metadata {
		// A dotted key is stored as a literal payload key ("meta_source.id") but
		// Qdrant reads a dot in a filter key as a nested path, so it would never
		// match — filter such keys in Go instead.
		if cond, ok := scalarCondition("meta_"+k, v); ok && !strings.Contains(k, ".") {
			must = append(must, cond)
			continue
		}
		if residual == nil {
			residual = make(map[string]any)
		}
		residual[k] = v
	}
	return must, residual
}

// scalarCondition builds a Qdrant condition for a scalar value. Qdrant's
// match.value takes only strings and booleans; numbers are matched with a range
// (gte==lte) so every numeric type — and a value stored as a float but filtered
// as an int, or vice versa — compares correctly. Non-scalars return false.
func scalarCondition(key string, v any) (map[string]interface{}, bool) {
	switch val := v.(type) {
	case string:
		return map[string]interface{}{"key": key, "match": map[string]interface{}{"value": val}}, true
	case bool:
		return map[string]interface{}{"key": key, "match": map[string]interface{}{"value": val}}, true
	case int, int32, int64, float32, float64:
		// Pass the value through unchanged so its JSON form matches what Put
		// stored — widening a float32 to float64 would change the serialized
		// number (0.1 -> 0.10000000149…) and never match.
		return numericRange(key, val), true
	default:
		return nil, false
	}
}

func numericRange(key string, v any) map[string]interface{} {
	return map[string]interface{}{"key": key, "range": map[string]interface{}{"gte": v, "lte": v}}
}

// matchResidual reports whether memMeta contains every residual key with a
// JSON-equal value, for the structured filters Qdrant cannot express.
func matchResidual(memMeta, residual map[string]any) bool {
	for k, want := range residual {
		got, ok := memMeta[k]
		if !ok {
			return false
		}
		ba, err1 := json.Marshal(got)
		bb, err2 := json.Marshal(want)
		if err1 != nil || err2 != nil || !bytes.Equal(ba, bb) {
			return false
		}
	}
	return true
}

func payloadToMemory(id string, vector []float32, payload map[string]interface{}) *memoryrails.Memory {
	// Use original_id from payload if available, otherwise use Qdrant UUID
	memID := id
	if v, ok := payload["original_id"].(string); ok {
		memID = v
	}

	mem := &memoryrails.Memory{
		ID:        memID,
		Embedding: vector,
	}

	if v, ok := payload["content"].(string); ok {
		mem.Content = v
	}
	if v, ok := payload["type"].(string); ok {
		mem.Type = memoryrails.MemoryType(v)
	}
	if v, ok := payload["importance"].(float64); ok {
		mem.Importance = v
	}
	if v, ok := payload["access_count"].(float64); ok {
		mem.AccessCount = int(v)
	}
	if v, ok := payload["created_at"].(string); ok {
		mem.CreatedAt, _ = time.Parse(time.RFC3339, v)
	}
	if v, ok := payload["updated_at"].(string); ok {
		mem.UpdatedAt, _ = time.Parse(time.RFC3339, v)
	}
	if v, ok := payload["last_accessed_at"].(string); ok {
		mem.LastAccessedAt, _ = time.Parse(time.RFC3339, v)
	}

	// Reconstruct metadata from the "meta_"-prefixed payload keys (see Put), so
	// a round-trip keeps it — including reserved scope keys.
	for k, v := range payload {
		if name, ok := strings.CutPrefix(k, "meta_"); ok {
			if mem.Metadata == nil {
				mem.Metadata = make(map[string]any)
			}
			mem.Metadata[name] = v
		}
	}

	return mem
}
