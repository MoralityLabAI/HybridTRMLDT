# PTL-TONAL-03: The tensor instrument

## Scope and contract

This is an interactive, local, sparse tensor laboratory inside the existing Orbis Tertius Packing Lab. It consumes the last returned PathRAG receipt. The backend, retrieval policy, evidence, and corpus remain unchanged. No model or GPU is required. The earlier monophonic cues and three-voice PathRAG counterpoint remain available.

For each of at most 12 distinct valid returned paths, each ordered node contributes a binary incidence entry

    T[p,s,e,r,q] = 1

where p is path ordinal, s is its zero-based step, e is the exact evidence ID, r is the incoming edge label (or start), and q is the reported repository. Repository metadata is joined by exact evidence identity using the first eight PPR entries and up to 256 evidence KV blocks. Structural header blocks are excluded. Missing and conflicting repository metadata have separate categories. No repository assignment is inferred from a path summary. Step is an ordinal, not a timestamp; subject and calendar axes require additional explicit metadata and are deferred.

The model stores at most 36 nonzero coordinates and never allocates the full dense five-dimensional array. Duplicate chains are eliminated; malformed paths and repeated IDs inside a path are rejected. All zeros mean absence from this bounded incidence representation, not a claim about the evidence or a global graph. Path IDs and repository strings are displayed locally with HTML escaping.

## Exact operations

- Index: choose all five coordinates to retrieve the scalar 0 or 1.
- Slice: fix any subset of axes and retain the free coordinates; empty slices are supported.
- Permute: move a chosen axis to the front, preserving all coordinate values under that permutation.
- Contract: form M[p,e] = sum over step, relation and repository of T, then G = M M^T. The no-repeated-ID condition makes M binary. The result counts exact shared IDs; diagonal entries count path length. The path overlap matrix has at most 144 stored entries.
- Outer product: choose path A and path B and form M[A,:] outer M[B,:], with at most nine nonzero entries. The Cartesian pairs do not assert graph edges.
- Path decomposition: present the exact fiber expansion T = sum_p e_p outer T_p. This is not a minimal CP decomposition or a tensor-rank estimate.

The UI presents named coordinates, shape, stored entries and the operation formula. It uses the last receipt only and requires no new server route. Previews are silent; an explicit Play operation button emits a score subject to the existing opt-in, volume, visibility and replay controls. Index 0/1 have different notes; slices and permutations encode coordinate order; contraction and outer products use two voices; path decomposition follows the ordered fiber entries. At most nine tones are scheduled; the score is a deterministic, possibly lossy excerpt of the exact numerical output. Pitch collisions carry no semantic claim. The display and score do not modify the retrieval result.

## Verification and reproduction

```bash
node MCP/PocketTl0n/tests/tonal_cascade.test.cjs
python -m unittest discover -s MCP/PocketTl0n -p "test_*.py" -v
```

102 assertions passed in a V8 sandbox on the extracted repository JavaScript with fake DOM, timers and Web Audio (46 previous, 56 new); the complete inline script parsed successfully. Added checks cover tensor shape and sparsity, deterministic metadata joins, missing/conflicting provenance, coordinate indexing and zero entries, slice order, inverse permutation, exact Gram intersections, Cartesian products, fiber reconstruction, storage bounds, bounded deterministic scores, audio opt-in and the actual UI render/update functions with synthetic receipts. Malicious-looking fixture strings are escaped in both controls and output. The UI tests check operation control visibility flags, incomplete scalar selection, silent preview and explicit playback.

The Node command is provided for local reproduction; this environment ran the equivalent JavaScript test body in V8, not Node CLI. No real browser, live corpus, Python suite, GPU or acoustic validation was run. A real dashboard session is still required to qualify layout, keyboard use, sound, latency and usefulness.

## PTL-TONAL-04 gate

Use a sanitized real receipt, obtain independent reference matrices, run the Node/Python regressions and exercise the instrument in a browser. Measure task accuracy and completion time with silent, monophonic and contrapuntal modes. Then add explicit chronological/subject metadata and, separately, lanes for actual agent execution traces.
