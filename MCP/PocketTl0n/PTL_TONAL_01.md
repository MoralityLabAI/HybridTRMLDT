# PTL-TONAL-01: Tonal Cascade

Prototype for Orbis Tertius, based on the Packing Lab checkpoint 3bafd6cacf636675c4df8face6dea2ee2e9c5586 (draft PR #67). Separate branch to avoid concurrent Neon edits.

The visual cue strip presents a small fixed musical motif for gallery traversal, folio focus, context packing, branch folding, Zettel saves and operation errors. Gallery keys and bounded identifier hashes choose a pitch register within a Dorian scale; the pitch has no claim about truth, semantic distance or actual tensor order. A successful context pack uses an ascending motif; a folded branch descends. The original video audio was unavailable; the palette is an original procedural composition.

Audio is off at page load, requires a user gesture, uses local Web Audio oscillators, and can be muted or replayed. Volume is capped, events coalesce for 85 ms, cues use at most five scheduled tones, and hidden pages cancel playback. Visual bars remain available in silent mode. No additional network requests, corpus writes, models, GPU work, or dependencies. The existing explorer already uses Three.js; this change adds no CDN dependency. Session-local only; no recording or cross-session persistence.

## Verification

- 28 deterministic JavaScript assertions passed in a V8 sandbox using fake Web Audio, timers and DOM. Includes silence before opt-in, deterministic pitch, bounds, coalescing, hidden-page cancellation, replay, clamping and unsupported audio.
- Full explorer inline JavaScript parsed successfully with Function constructor.
- Reproduce: `node MCP/PocketTl0n/tests/tonal_cascade.test.cjs`.
- Real browser, speaker/headphone levels, HUD layout at narrow widths, Python regression suite and live corpus interaction remain untested. No claim of measured latency or usability.

## Next gate

Run a local dashboard on the existing corpus, check desktop/mobile HUD, test the explicit enable/mute/replay interaction, compare cue recognition and navigation task times against silence, and record browser-specific audio behavior. Keep this as a presentation layer independent of evidence verification and retrieval policy.
