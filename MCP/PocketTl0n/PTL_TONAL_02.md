# PTL-TONAL-02: Path counterpoint

## Design

Extends PTL-TONAL-01 in the Orbis Tertius explorer. A successful Packing Lab response can now generate a three-voice score from the actual ordered PathRAG `relational_paths` receipt. The existing backend (`relational_packing.py:pathrag_prune_and_order`) emits node IDs, directed edge types and a flow-derived reliability score. This feature uses only node IDs and edge types for music; reliability scores, retrieval scores, summary text, and the decorative 3D arcs do not determine relationships or evidentiary validity.

- Scan at most the first 12 returned paths, retaining the first three distinct valid chains with 2–3 nodes.
- One lane per chain, preserving node order. Repeated exact node IDs across retained lanes share a pitch and have outlined visual markers. Distinct IDs can collide in pitch; only exact IDs determine the markers.
- Nine existing edge types map to distinct inter-note intervals from 180 to 280 ms; unknown types use a neutral 250 ms. The mapping is an authored rhythmic vocabulary, not a mathematical measure of dependency strength or truth.
- Lane timbres alternate sine and triangle. Start times are staggered by 45 ms; amplitude is divided by lane count. At most nine tones per score and a score duration of at most 830 ms (plus the existing 85 ms event coalescing and 25 ms audio scheduling lead).
- The HUD shows one colored row per chain, outlined shared notes and a path/shared-node count. A folded receipt is labeled Fold; absent or malformed PathRAG paths fall back to the original pack/fold cue.
- No raw IDs or query text in the generated score object; no audio transmission, recording, new server API or additional dependency. Sound remains off until an explicit user gesture. A second toggle while the browser's resume promise is pending cancels the enable request.

The score is a bounded presentation of candidate retrieval chains, not independent agent execution traces or verification of their claims. A genuine multi-agent trace adapter remains future work.

## Reproduction

From the repository root:

```bash
node MCP/PocketTl0n/tests/tonal_cascade.test.cjs
python -m unittest discover -s MCP/PocketTl0n -p "test_*.py" -v
```

The 46 deterministic JavaScript assertions (28 previous, 18 new) passed against the extracted implementation in a V8 sandbox with fake Web Audio, timers and DOM. The complete inline explorer script parsed. New assertions cover exact shared-ID matching, ordered typed edge rhythm, deterministic output, bounded selection and scheduling, rejection of malformed chains, no fabricated paths from PPR alone, unknown edge fallback, folded receipt metadata, mute/replay/visibility, and cancellation of a pending enable request. Fixtures are synthetic and match the inspected backend receipt schema. The Python suite and real browser audio/UI were not run; no subjective listening test, performance or usability result is claimed.

## Next gate

Run the dashboard with PathRAG enabled on a local corpus; obtain a sanitized receipt with at least two shared-node chains. Compare path recognition, shared-evidence recognition and navigation time against silent and monophonic controls. Check audio on supported browsers, keyboard access, visual readability at small window sizes, rapid replay, mute and tab hiding. Add an explicit optional score mode and trace-derived lanes only once the basic interaction is validated.
