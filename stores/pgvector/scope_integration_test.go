//go:build integration

package pgvector

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/promptrails/memoryrails"
)

// TestScopeAndMetadataRoundTrip verifies, against a real Postgres+pgvector, that
// metadata survives a store/read cycle and that the metadata filter isolates by
// value for both string (scope) and numeric metadata.
func TestScopeAndMetadataRoundTrip(t *testing.T) {
	s := newTestStore(t)
	ctx := context.Background()
	emb := []float32{1, 0, 0}

	put := func(id, user string, extra map[string]any) {
		md := map[string]any{"__user_id": user}
		for k, v := range extra {
			md[k] = v
		}
		if err := s.Put(ctx, &memoryrails.Memory{ID: id, Content: id, Type: memoryrails.TypeFact, Embedding: emb, Metadata: md}); err != nil {
			t.Fatalf("put %s: %v", id, err)
		}
	}
	put("bob", "bob", map[string]any{"count": 3})
	put("alice", "alice", nil)

	// Metadata round-trips through Get (the converter used to drop it).
	got, err := s.Get(ctx, "bob")
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	if got.Metadata["__user_id"] != "bob" {
		t.Errorf("metadata not restored on read: %+v", got.Metadata)
	}

	// String (scope) filter isolates.
	res, err := s.Search(ctx, emb, memoryrails.SearchOptions{
		Metadata: map[string]any{"__user_id": "alice"}, Threshold: 0.1, Limit: 10,
	})
	if err != nil {
		t.Fatalf("scoped search: %v", err)
	}
	if len(res) != 1 || res[0].Memory.ID != "alice" {
		t.Fatalf("scope filter should isolate alice, got %+v", res)
	}

	// Numeric filter matches now that Put stores typed JSON (not stringified).
	res, err = s.Search(ctx, emb, memoryrails.SearchOptions{
		Metadata: map[string]any{"count": 3}, Threshold: 0.1, Limit: 10,
	})
	if err != nil {
		t.Fatalf("numeric search: %v", err)
	}
	if len(res) != 1 || res[0].Memory.ID != "bob" {
		t.Errorf("numeric metadata filter should match bob, got %+v", res)
	}
}

func TestListStableAcrossPagesOnEqualTimestamps(t *testing.T) {
	s := newTestStore(t)
	ctx := context.Background()
	emb := []float32{1, 0, 0}
	ts := time.Now().UTC().Truncate(time.Second)
	const n = 120
	for i := 0; i < n; i++ {
		if err := s.Put(ctx, &memoryrails.Memory{ID: fmt.Sprintf("p-%03d", i), Content: "x", Type: memoryrails.TypeFact, Embedding: emb, CreatedAt: ts, UpdatedAt: ts}); err != nil {
			t.Fatalf("put %d: %v", i, err)
		}
	}
	// Page with equal timestamps; the id tie-breaker must keep paging stable.
	seen := map[string]bool{}
	for offset := 0; ; offset += 40 {
		page, err := s.List(ctx, memoryrails.ListOptions{Limit: 40, Offset: offset})
		if err != nil {
			t.Fatalf("list offset %d: %v", offset, err)
		}
		for _, m := range page {
			if seen[m.ID] {
				t.Fatalf("duplicate id %q across pages (no unique tie-breaker)", m.ID)
			}
			seen[m.ID] = true
		}
		if len(page) < 40 {
			break
		}
	}
	if len(seen) != n {
		t.Errorf("paging missed rows: saw %d of %d", len(seen), n)
	}
}
