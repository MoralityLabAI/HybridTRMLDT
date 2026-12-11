# DORY-LDT-DISTILL-01

An executable first slice for a local Dory Q4 teacher and CPU two-state recurrent student, with host-verified typed transitions. Parent HybridTRMLDT 8446ca17adfd9f7e4a600c6f398c7cb40962933e. Prior work: LoopedTransformers/DoryGym LOCAL.md and bench.py (localhost runtime); BPD CAPSPIKE-03 phase6_distill_discovery.py at 029938fdcf1f6482134d3ee1e76a0c7b943a6238 (matched-world controls); HybridTRMLDT trm_skill_gym/modules.py (two-state recurrence contract). No AGENTS.md at parent root or research_gym (404); follow related repository custody instructions and pinned EvalMath skill 814bc8f4bdac895f13c2811a204ba711503b8516.

## Replay offline

From the new directory:

    python -m unittest -v test_gym
    python gym.py make --out roster.json --train 4 --dev 3 --queries 2
    python gym.py harvest --roster roster.json --out harvest.jsonl --fixture
    python student.py --roster roster.json --harvest harvest.jsonl --out smoke --width 32 --updates 2 --batch 2 --seconds 120

Use new output paths and keep runs outside Git. Python 3, torch, psutil required; no dependency install or model downloads performed. Live request uses localhost HTTP only; redirects and proxies forbidden. Explicit local model hash, runtime revision, cache and startup log required. Server logs and the runtime inventory are operator evidence; this adapter cannot attest that the live process actually loaded the reported model or loops. Confirm manually under the existing 3050 lease and external telemetry/watchdog. Do not launch a second GPU job alongside THETA-03 unless memory and thermal coexistence passes; alternating leases is preferable.

    python gym.py make --out roster-live.json --train 12 --dev 8 --queries 4
    python gym.py harvest --roster roster-live.json --out teacher.jsonl --url http://127.0.0.1:8080 --gguf LOCAL_Q4_GGUF --sha256 ACTUAL_HASH --server-log STARTUP_LOG --runtime-revision ACTUAL_PIN --loops 1 --cache per_loop --max-seconds 1800
    python student.py --roster roster-live.json --harvest teacher.jsonl --out student-live --width 32 --updates 40 --batch 4 --ram-mib 1536 --seconds 1800

Audit the existing DoryGym-compatible local build; Q4 availability is not asserted by the scaffold. Use actual runtime flags and model alias dory; do not substitute Q5 silently. Repeat with separate verified server configuration if testing native loop depths. Use actual shared host RAM headroom; CPU student disables CUDA and checks incremental RSS and available memory cooperatively; external watchdog required. CPU guard does not include the separately hosted teacher process. Do not double-count the 6 GB allowance shared with THETA-03 and TRM Foundry.

## Scientific scope

Pointer and affine worlds have deterministic unique step-by-step certificates, grouped by transition-table hash across splits. Thus a fully verified teacher certificate is identical to the analytical certificate. This first lane primarily audits teacher yield, repair and selection bias, and the effect of correct intermediate supervision versus answer-only or shuffled labels. A teacher-vs-analytical matched trace gain would signal a parity/implementation problem here. The eight arms use paired initialization, updates, batch sizes and held development cases. Repair arms are conditional on admitted repair examples; retain all rejected attempts, but do not train on rejected labels. Root effects are grouped by world; a single fit seed and development-only worlds cannot establish a general mechanism or independent confirmation. No hidden teacher states: output certificates are explicit structured proposals. The student exposes predicted answer and transition trajectories, z-displacement, first/lost correctness, and checkpoint/optimizer hashes; no full latent tensors or live LDT feedback yet. Host verifier accepts the prefix of valid student steps and never substitutes correct steps. The model is a TRM-style shared MLP with two states, not a faithful native Sudoku TRM implementation. Start small; for 5–20M, benchmark widths 1088/1280/1664/2176 and count real parameters, with matched compute and fresh seed cohorts. Disk budget matters: full model+optimizer checkpoints at 0, 1, 10, 25, 50, 100 and final can be large; use approved local storage and external disk cap. No native size runs yet.

Next, port the CAPSPIKE typed DSL or existing HybridTRMLDT deduction tasks with multiple valid certificates/operators and separately verify each operation; use analytical matched-root and matched-label budgets, random/analytical selection and canonical collapse audit. Only in that lane can teacher trace diversity potentially add information. Preserve existing sealed cohorts. Do not promote results into DataGoblin until its curated train-only import contract is validated; the current JSONL is an intermediate export, not an integrated curation recipe. BPD full checkpoint trajectories, activation patches, CPU/GPU overlap and adaptive curation are future extensions. No Theta dependency.

## Engineering receipt

Local CPU, Torch 2.10.0+cpu, NumPy 2.3.5. Five unit tests and py_compile pass after correcting the expected fixture repair count from 3 to 5; all eight 9,558-parameter arms completed two optimizer updates. 8 train worlds/16 queries, 6 development worlds/12 queries; fixture admitted 13/16, repaired 5, rejected 3. Identical final weight hashes in teacher-answer/analytic-matched, teacher-trace/analytic-trace and repaired-trace/matched analytic arms. Raw dev accuracy 3/12 except analytic full 4/12; certified 0/12 in all arms. Zero scientific units. Sampled student peak RSS 331984896 bytes, internal wall time 0.2857 s. No live Dory, CUDA, 5–20M training, full-checkout tests or hosted CI run. No scientific EvalMath preflight possible on engineering fixtures. See smoke_receipt.json.

## Live Neon Execution Extensions (Phases A–F)

See [REPORT.md](REPORT.md) and compact receipts under [receipts/](receipts/) for complete live execution findings on Neon (`RTX 3050 4 GiB`, `Dory-1.0-3.98B-Q4_K_M`, `brianchmielNV/llama.cpp@98a74c97`).

Added modules (keeping `gym.py`, `student.py`, and `test_gym.py` unmodified for exact Phase B parity):

- `dory_server.py`: Audited localhost-only (`127.0.0.1`) OpenAI `/v1/chat/completions` bridge over native `dory_q8_context`, supporting `--loops 1|2|4`, `--reasoning off|on|efficient`, pinned ChatML template verification, verbatim startup log capture, and soft thermal pacing.
- `harvest_harness.py`: End-to-end live harvest runner pairing `dory_server.py` with `gym.py` (`--mode canonical`) or `noncanonical_gym.py` (`--mode noncanonical`) under `vramorama` and `thermal_supervisor.py`.
- `noncanonical_gym.py`: Multi-path host-verified `capspike_coda` (CAPSPIKE-03/04) and `typed_deduction` (HybridTRMLDT multi-path lattice) environments with canonical-collapse and macro-shortcut audits.
- `noncanonical_student.py`: Matched-root, matched-budget slot-equivariant two-state recurrent student tournament (7 arms) measuring certificate validity, program length, `transfer_mod` generalization, and reusable recurrent `z`-operation clustering.
- `foundry_integration.py`: Verifier-approved train-only Foundry/DataGoblin trace export (`export-traces`), CPU 5–20M width scaling (`bench-widths` for `1088, 1280, 1664, 2176`), and instrumented circuit studies (`study-circuits` with checkpoints, minibatches, `y`/`z` trajectories, gradients, FP64 spherical BPD + EvalMath v2 preflight, PCA, and TinyLoRA SVD).
- `test_extensions.py`: Unit tests covering `dory_server`, noncanonical multi-path verification and tournament, FP64 BPD geometry certificates, 5–20M parameter counts, and EvalMath v2 preflight schema (`python -m unittest -v test_gym test_extensions`).
