# GYM-02 engineering closeout addendum

Historical source: c1178d616e56bd62a7f20ded69632e72f797f7d3. No historical numerical results, frozen policies, datasets or Stage A source files changed.

Two historical test functions (test_extended_gym.py and test_gym02_closeout.py) generated confirm_v2 root 0. This root (9000000..9009999) is retired and must never count as fresh confirmation. The earlier "confirm_v2_roots_touched=0" receipt accurately describes the campaign runner, not all test-time generation. Preserve it as historical evidence. The remaining namespace is procedurally guarded: direct seeded family calls and the GDK entry point reject reserved seeds; explicit diagnostic suite construction is limited to the exposed GYM-01 roots, and fresh confirm_v2 generation requires a consistent registration with a passed preflight, registered roots and final registration digest. The unit tests use synthetic_custody_test instead. Future registration starts at root 1, subject to fresh scientific approval and power; no confirmation is authorized or executed by this closeout. Root index limit 99 prevents namespace spill. These are programmatic custody rules, not cryptographic secrecy: seeds and historical frozen Stage A generators remain inspectable and must not be used to regenerate reserved data.

The replay envelope now requires the v2 manifest, both nonempty JSONL files, recorded SHA-256, lengths/counts, evidence/family/root accounting, split nonoverlap, root cap, canonical CAS filenames, byte digests, inventory and path containment. Existing semantic training-certificate replay follows envelope validation. Routing artifacts are hash/size checked; routing records remain a separate evaluation stream. An optional independently pinned manifest SHA-256 is supported by the replay CLI. A self-reported manifest is not an authenticity proof. The original records lack explicit seed metadata; the root/split labels are checked and provenance depends on the pinned source and generator custody. Export writes an unqualified provisional manifest before replay and replaces it only after successful replay. No corpus admission yet.

Six new dependency-free guard tests passed locally on synthetic files without solver execution or formula generation. Exact Git blob parity verified for closeout_guards.py and test_closeout_guards.py. The changed integration files still require the full solver-backed suite and replay of the committed CAS corpus on pinned Linux/WSL or hosted CI. The original 22-test receipt predates these changes. No new controller fitting, pilot or confirmation run.

Local commands from this directory:

```sh
python -m unittest -v test_closeout_guards
# Use the pinned solver environment and build commands from RESULTS_GYM02.md.
python -m unittest -v test_gym test_extended_gym test_gym02_closeout test_closeout_guards
python datagoblin_export.py --replay-only --out-dir results/datagoblin_v2
python gdk_recipe.py smoke --root-index 0
```

Keep tuned_static as deployment reference and selective_deliberation experimental_only. Merge only after integration tests and independent corpus replay pass; no additional SAT controller research needed.
