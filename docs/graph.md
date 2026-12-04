# Knowledge Graph

Vector recall finds memories that *read* like the query. A **knowledge graph**
adds the structural dimension: entities (people, places, things) and the typed
relations between them, so a recall can follow connections a purely semantic
search would miss — the user's employer when the query only names the user, the
city when it only names the company.

It is entirely optional and additive: without `WithGraph`, nothing changes.

```go
mgr := memoryrails.NewManager(embedder, store,
    memoryrails.WithGraph(myExtractor, memoryrails.NewInMemoryGraphStore(),
        memoryrails.WithGraphHops(1),          // how far to walk (default 1)
        memoryrails.WithGraphMaxExpansion(10), // cap on added memories (default 10)
    ),
)

// Storing a memory also extracts its entities/relations into the graph.
mgr.Remember(ctx, "Alice works at Acme", memoryrails.TypeFact, nil)
mgr.Remember(ctx, "Acme is based in Bonn", memoryrails.TypeFact, nil)

// RecallGraph expands the vector matches along the graph.
results, _ := mgr.RecallGraph(ctx, "where does Alice work?",
    memoryrails.RecallOptions{Limit: 5})
// The "Acme is based in Bonn" memory comes back too (SearchResult.GraphExpanded),
// reached through the shared "Acme" entity.
```

## Extraction is yours (BYO-LLM)

MemoryRails does not call an LLM. You supply an `EntityExtractor`;
`BuildExtractionPrompt` and `ParseExtraction` are the two halves of a standard
LLM-backed one, mirroring [consolidation](consolidation.md):

```go
type EntityExtractor interface {
    Extract(ctx context.Context, content string) (Extraction, error)
}

func (e myExtractor) Extract(ctx context.Context, content string) (memoryrails.Extraction, error) {
    raw, err := e.llm.Complete(ctx, memoryrails.BuildExtractionPrompt(content))
    if err != nil {
        return memoryrails.Extraction{}, err
    }
    return memoryrails.ParseExtraction([]byte(raw))
}
```

## The graph store

`GraphStore` holds entities and relations, separate from the vector `Store`:

```go
type GraphStore interface {
    AddEntity(ctx, Entity) error
    AddRelation(ctx, Relation) error
    GetEntity(ctx, id) (*Entity, error)
    Neighbors(ctx, entityID, NeighborOptions) ([]Relation, error)
    RelationsByMemory(ctx, memoryID) ([]Relation, error)
    Close() error
}
```

`NewInMemoryGraphStore()` is a process-local implementation for development,
tests and single-process agents. Each relation is tagged with the memory it came
from (`MemoryID`), which is how `RecallGraph` walks back from an entity to the
source memories.

## Scope

Graph expansion honors the recall's own filters: a memory reached through a
shared entity is only returned when it passes the same `Scope`, `Type` and
`Metadata` as the `RecallGraph` call, so a scoped recall never leaks another
subject's memories across a shared entity. Expanded memories are access-tracked
like direct matches (unless `UpdateAccess: false`).

Graph population runs on `Remember` (and on a consolidation `add`). Updating or
deleting a memory does not currently re-sync its graph relations, but a deleted
memory is never surfaced by `RecallGraph` (it is fetched fresh from the store and
skipped when gone). For a temporal, self-reconciling graph, pair it with
[consolidation](consolidation.md).
