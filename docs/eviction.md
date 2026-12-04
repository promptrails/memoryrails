# Eviction

[Scoring](scoring.md) decays a memory's importance over time but never removes
anything. **Eviction** bounds the store: it drops memories past a TTL, and
keeps the total under a cap by evicting the least important.

```go
mgr := memoryrails.NewManager(embedder, store,
    memoryrails.WithEviction(memoryrails.EvictionConfig{
        MaxMemories: 10000,           // keep at most this many (0 = no cap)
        TTL:         30 * 24 * time.Hour, // drop memories idle this long (0 = no TTL)
        AutoPrune:   false,           // run Prune after each store (off by default)
    }),
)

deleted, _ := mgr.Prune(ctx) // returns how many were evicted
```

## How Prune works

`Prune`:

1. Evicts every memory **past the TTL** — measured from when it was last
   accessed, or, if it was never accessed, from when it was created, so a memory
   that keeps being recalled is not evicted.
2. If still **over `MaxMemories`**, evicts the lowest-importance memories until
   the cap is met (ties broken by oldest access).

It returns how many it deleted, and is a no-op when no eviction is configured.

## Scope and automatic pruning

`Prune` can be limited to one subject or type:

```go
mgr.Prune(ctx, memoryrails.PruneOptions{
    Scope: memoryrails.Scope{UserID: "u-123"},
    Type:  memoryrails.TypeConversation,
})
```

Set `AutoPrune: true` to run `Prune` after each `Remember`/`Consolidate`.
It is off by default because pruning scans the store; for a large store prefer
calling `Prune` on a schedule.

## Known limitations (OpenSearch)

These are narrow, OpenSearch-only edges tracked for a later release:

- **Legacy indexes**: an index created before v0.4.0 has documents without the
  `id` field eviction pages by. The mapping is applied on open (new writes are
  fine), but existing documents are not backfilled, so pruning can miss old
  documents that share a `created_at`. Reindex a pre-0.4.0 index to be safe.
- **Refresh lag**: `Recall` updates access timestamps with a write that is not
  immediately visible to search, while pruning scans via search. A prune run in
  the sub-second window after a recall can act on a stale timestamp and evict a
  memory that was just accessed. Space scheduled pruning away from read bursts,
  or rely on `MaxMemories` (importance-based) rather than a tight `TTL`.
