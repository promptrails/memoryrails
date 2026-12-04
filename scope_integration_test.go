package memoryrails_test

import (
	"context"
	"database/sql"
	"testing"

	_ "github.com/mattn/go-sqlite3"

	"github.com/promptrails/memoryrails"
	"github.com/promptrails/memoryrails/stores/inmemory"
	"github.com/promptrails/memoryrails/stores/sqlite"
)

// sameVecEmbedder embeds every text to the same vector, so similarity never
// separates memories — only the scope filter can. That makes it a clean probe
// for whether scoping actually isolates in a real backend.
type sameVecEmbedder struct{}

func (sameVecEmbedder) Embed(context.Context, string) ([]float32, error) {
	return []float32{1, 0, 0}, nil
}

func (sameVecEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i := range texts {
		out[i] = []float32{1, 0, 0}
	}
	return out, nil
}

func (sameVecEmbedder) Dimensions() int { return 3 }

// TestScopeIsolatesInSQLiteStore proves scoping isolates memories in a real
// store (not only the in-memory mock), which is where the metadata filter has
// to run in SQL/Go rather than being assumed.
func TestScopeIsolatesInSQLiteStore(t *testing.T) {
	db, err := sql.Open("sqlite3", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	defer db.Close()
	store, err := sqlite.New(db)
	if err != nil {
		t.Fatalf("new store: %v", err)
	}
	mgr := memoryrails.NewManager(sameVecEmbedder{}, store)
	ctx := context.Background()

	if _, err := mgr.Remember(ctx, "bob likes coffee", memoryrails.TypeFact, nil,
		memoryrails.RememberOptions{Scope: memoryrails.Scope{UserID: "bob"}}); err != nil {
		t.Fatalf("remember bob: %v", err)
	}
	if _, err := mgr.Remember(ctx, "alice likes tea", memoryrails.TypeFact, nil,
		memoryrails.RememberOptions{Scope: memoryrails.Scope{UserID: "alice"}}); err != nil {
		t.Fatalf("remember alice: %v", err)
	}

	res, err := mgr.Recall(ctx, "drinks", memoryrails.RecallOptions{
		Scope:     memoryrails.Scope{UserID: "alice"},
		Threshold: 0.1,
	})
	if err != nil {
		t.Fatalf("recall: %v", err)
	}
	if len(res) != 1 {
		t.Fatalf("scoped recall should return only alice's memory, got %d", len(res))
	}
	if res[0].Memory.Content != "alice likes tea" {
		t.Errorf("leaked another user's memory: %q", res[0].Memory.Content)
	}
}

// TestStructuredMetadataDoesNotPanic covers recalling with a nested metadata
// value against the in-memory store, which used to panic comparing slices with
// interface inequality.
func TestStructuredMetadataDoesNotPanic(t *testing.T) {
	mgr := memoryrails.NewManager(sameVecEmbedder{}, inmemory.New())
	ctx := context.Background()
	md := map[string]any{"tags": []any{"a", "b"}}

	if _, err := mgr.Remember(ctx, "tagged memory", memoryrails.TypeFact, md); err != nil {
		t.Fatalf("remember: %v", err)
	}
	res, err := mgr.Recall(ctx, "q", memoryrails.RecallOptions{Metadata: md, Threshold: 0.1})
	if err != nil {
		t.Fatalf("recall with structured metadata: %v", err)
	}
	if len(res) != 1 {
		t.Errorf("expected the tagged memory back, got %d", len(res))
	}
}
