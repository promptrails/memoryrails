//go:build integration

package opensearch

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/promptrails/memoryrails"
)

func liveURL() string {
	if v := os.Getenv("TEST_OPENSEARCH_URL"); v != "" {
		return v
	}
	return "http://localhost:9200"
}

const liveIndex = "memoryrails_test"

func newLiveStore(t *testing.T) *Store {
	t.Helper()
	// Clean slate: drop the index so each test starts fresh (and so the current
	// mapping — dynamic_template, id — is applied).
	req, _ := http.NewRequest(http.MethodDelete, liveURL()+"/"+liveIndex, nil)
	if resp, err := http.DefaultClient.Do(req); err == nil {
		resp.Body.Close()
	}
	s, err := New(liveURL(), liveIndex, 3,
		WithRegion("us-east-1"),
		WithStaticCredentials("local", "local", ""),
		WithService("es"),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return s
}

func refresh(t *testing.T) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, liveURL()+"/"+liveIndex+"/_refresh", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("refresh: %v", err)
	}
	resp.Body.Close()
}

func TestLiveScopeIsolation(t *testing.T) {
	s := newLiveStore(t)
	ctx := context.Background()
	emb := []float32{1, 0, 0}
	put := func(id, user string) {
		if err := s.Put(ctx, &memoryrails.Memory{ID: id, Content: id, Type: memoryrails.TypeFact, Embedding: emb, Metadata: map[string]any{"__user_id": user}}); err != nil {
			t.Fatalf("put %s: %v", id, err)
		}
	}
	put("os-bob", "bob")
	put("os-alice", "alice-eu") // a value an analyzer would tokenize on the hyphen
	refresh(t)

	got, err := s.Get(ctx, "os-bob")
	if err != nil || got == nil || got.Metadata["__user_id"] != "bob" {
		t.Fatalf("metadata round-trip: %v %+v", err, got)
	}

	res, err := s.Search(ctx, emb, memoryrails.SearchOptions{
		Metadata: map[string]any{"__user_id": "alice-eu"}, Threshold: 0.0, Limit: 10,
	})
	if err != nil {
		t.Fatalf("scoped search: %v", err)
	}
	if len(res) != 1 || res[0].Memory.ID != "os-alice" {
		t.Fatalf("scope must isolate alice-eu exactly, got %+v", res)
	}
}

func TestLiveSearchAfterPaginates(t *testing.T) {
	s := newLiveStore(t)
	ctx := context.Background()
	emb := []float32{1, 0, 0}
	const n = 120
	for i := 0; i < n; i++ {
		if err := s.Put(ctx, &memoryrails.Memory{ID: fmt.Sprintf("os-%03d", i), Content: "x", Type: memoryrails.TypeFact, Embedding: emb}); err != nil {
			t.Fatalf("put %d: %v", i, err)
		}
	}
	refresh(t)

	seen := map[string]bool{}
	cursor := ""
	for {
		page, next, err := s.Scroll(ctx, cursor, 40, "")
		if err != nil {
			t.Fatalf("scroll: %v", err)
		}
		for _, m := range page {
			if seen[m.ID] {
				t.Fatalf("search_after returned a duplicate id %q", m.ID)
			}
			seen[m.ID] = true
		}
		if next == "" {
			break
		}
		cursor = next
	}
	if len(seen) != n {
		t.Errorf("search_after missed documents: saw %d of %d", len(seen), n)
	}
}

func TestExistingIndexGetsMappingApplied(t *testing.T) {
	url := liveURL()
	// Drop, then create an OLD-style index with no `id` field and no metadata
	// keyword template.
	delReq, _ := http.NewRequest(http.MethodDelete, url+"/"+liveIndex, nil)
	if resp, err := http.DefaultClient.Do(delReq); err == nil {
		resp.Body.Close()
	}
	oldMapping := `{"settings":{"index":{"knn":true}},"mappings":{"properties":{"content":{"type":"text"},"created_at":{"type":"date"}}}}`
	putReq, _ := http.NewRequest(http.MethodPut, url+"/"+liveIndex, strings.NewReader(oldMapping))
	putReq.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(putReq)
	if err != nil {
		t.Fatalf("create old index: %v", err)
	}
	resp.Body.Close()

	// New on an existing index must apply the new mapping (id + template).
	if _, err := New(url, liveIndex, 3, WithRegion("us-east-1"), WithStaticCredentials("local", "local", ""), WithService("es")); err != nil {
		t.Fatalf("New: %v", err)
	}

	getReq, _ := http.NewRequest(http.MethodGet, url+"/"+liveIndex+"/_mapping", nil)
	resp, err = http.DefaultClient.Do(getReq)
	if err != nil {
		t.Fatalf("get mapping: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	m := string(body)
	if !strings.Contains(m, `"id"`) || !strings.Contains(m, "dynamic_templates") {
		t.Errorf("existing index was not migrated (no id/template): %s", m)
	}
}
