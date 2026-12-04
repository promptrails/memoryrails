# Consolidation

`Remember` always appends, so storing "prefers dark mode" and later "prefers
light mode" leaves two contradictory memories. **Consolidation** instead lets a
model reconcile a new memory with the similar ones already stored — adding,
updating or deleting — so memory revises itself instead of piling up duplicates.

MemoryRails does not call an LLM itself. You supply a `Consolidator`; the two
helpers `BuildConsolidationPrompt` and `ParseDecisions` are the halves of a
standard LLM-backed one, so it is usually a few lines:

```go
type llmConsolidator struct{ llm MyLLM }

func (c llmConsolidator) Decide(ctx context.Context, candidate string, existing []*memoryrails.Memory) ([]memoryrails.Decision, error) {
    prompt := memoryrails.BuildConsolidationPrompt(candidate, existing)
    raw, err := c.llm.Complete(ctx, prompt)
    if err != nil {
        return nil, err
    }
    return memoryrails.ParseDecisions([]byte(raw))
}

mgr := memoryrails.NewManager(embedder, store,
    memoryrails.WithConsolidator(llmConsolidator{llm},
        memoryrails.WithConsolidationCandidates(5),  // how many similar memories to show
        memoryrails.WithConsolidationThreshold(0.7), // how similar they must be
    ),
)

res, _ := mgr.Consolidate(ctx, "prefers light mode now", memoryrails.TypeFact, nil)
// res.Added / res.Updated / res.Deleted report what changed.
```

## How it works

`Consolidate`:

1. Embeds the candidate and searches for the most similar existing memories
   (within the given [scope](scoping.md) and type, above the threshold).
2. Calls the `Consolidator` with the candidate and those memories.
3. Applies each `Decision`:
   - `ActionAdd` — store the candidate (or the decision's `Content`) as new.
   - `ActionUpdate` — replace an existing memory's content (re-embedding it).
   - `ActionDelete` — remove an existing memory the candidate contradicts.
   - `ActionNoop` — the candidate is redundant; do nothing.

`Remember` is unchanged and still appends; `Consolidate` is the deduplicating
counterpart, and errors if no consolidator is configured.

## The helpers

- `BuildConsolidationPrompt(candidate, existing)` renders a standard instruction
  that asks the model to return the operations as a JSON array.
- `ParseDecisions(raw)` reads that reply. It accepts a bare JSON array, an object
  with a `decisions`/`operations` array, and output wrapped in a ` ```json ` code
  fence, so most model replies parse without massaging.

Write your own prompt and parser when you need different behavior — the
`Consolidator` interface is all `Consolidate` requires.
