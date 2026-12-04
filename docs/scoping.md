# Scoping

A `Scope` isolates memories by subject — a user, a session, an agent — so a
recall sees only the memories that belong to the same subject:

```go
scope := memoryrails.Scope{UserID: "u-123", SessionID: "s-456"}

// Tag a memory with the subject on store.
mgr.Remember(ctx, "prefers dark mode", memoryrails.TypeFact, nil,
    memoryrails.RememberOptions{Scope: scope})

// Recall only that subject's memories.
mgr.Recall(ctx, "preferences?", memoryrails.RecallOptions{Scope: scope})
```

```go
type Scope struct {
    UserID    string
    SessionID string
    AgentID   string
}
```

## How it works

A scope is carried as reserved metadata keys (`__user_id`, `__session_id`,
`__agent_id`), so every store isolates on it with the metadata matching it
already does — **no store needs to know about scoping**, and it composes with
your own metadata filters.

An empty field is not part of the scope (it matches any value), so a `Scope`
with only `UserID` set isolates by user across all of that user's sessions and
agents. An entirely empty `Scope` recalls across everything, exactly as before.

Scoping also narrows [consolidation](consolidation.md) (a candidate is only
reconciled against the same subject's memories) and [eviction](eviction.md)
(`Prune` can run within one subject).

## Known limitation (Qdrant metadata filters)

Scope values are strings and are pushed to Qdrant natively, so scope isolation
is unaffected. But a **structured** metadata filter (a map/slice value) or a
metadata key containing a dot is applied in Go over the first 10,000 vector
hits; a match ranked beyond that ceiling in a very large collection can be
missed. String, number and boolean metadata filters — and all scope filters —
are not affected. Tracked for a later release.
