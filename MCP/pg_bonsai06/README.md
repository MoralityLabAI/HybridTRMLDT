# PG-BONSAI-06: Discriminative Epistemic Control and Causal Memory

Successor to `PG-BONSAI-05` (`457b426`) implementing:
- **PG05 Audit (`PG05_AUDIT.md`, `runs/pg05_audit.json`):** Documents 100% Markov sufficiency (`0/851` ambiguous states), `144/144` privileged `ready` flag leakage, and the every-step sham bug (`42/80` vs `74/80` single-step) explaining PG05's `80/80` ceiling.
- **Corpus Admission (`admit_corpus.py`, `corpus/manifest.json`):** Admits `6,017` train examples (`1,905,564` `SmolLM2` tokens, `295,819` supervised tokens, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`) across `PG01–03` and `PG05` (`97` test rows quarantined, `780` duplicates removed). `PG04` (`28,896` candidates) remains blocked pending `pg_bonsai04_complete.zip`.
- **Mathematics & Lean 4 (`math/THEORY.md`, `math/oracles.py`, `lean/PgBonsai06.lean`):** Continuation-relative memory bounds, approximate quotient regret, authority-preserving abstraction, higher-order conflict hypergraphs, and erasure invariance (kernel-checked in Lean `v4.34.1`, zero `sorry`).
- **Discriminative Gym & Controllers (`gym.py`, `models.py`, `train_and_eval.py`, `eval_router_and_selfmodel.py`):** 8 progressive levels, catalog sizes `8/16/32/64`, horizons `4..64`, zero privileged flags, multi-seed CPU-only (`4` threads, `287.2 MiB` live PeakWS `< 3 GiB`), `SelfModel06` 6-target calibration, powered `96`-null BPD donor contrasts (`EvalMath` rank & Holm adjustment).
- **Native MCP SDK & Installable Goose GDK (`qualify_mcp_sdk.py`, `gdk_app/`, `adapter_trainer.py`):** `mcp-2.3.0` interoperability (`6/6`) against `MCP/mcp03/goblin_server.py` + `pg06-gdk` installable package supporting neural checkpoints, deterministic fallback, and gym+GDK SFT/DPO LoRA & 1-bit (`binary_ste`) adapter training.

## Reproduction

```bash
python MCP/pg_bonsai06/math/test_oracles.py -v
python MCP/pg_bonsai06/test_gym.py -v
python MCP/pg_bonsai06/test_gdk.py -v
python MCP/pg_bonsai06/test_adapter.py -v
lean MCP/pg_bonsai06/lean/PgBonsai06.lean
python MCP/pg_bonsai06/admit_corpus.py
python MCP/pg_bonsai06/train_and_eval.py
python MCP/pg_bonsai06/eval_router_and_selfmodel.py
```

## Goose GDK Installation & Usage

```bash
pip install -e MCP/pg_bonsai06/gdk_app
pg06-gdk --n 8 --out runs/gdk_fallback_receipts.json
pg06-gdk --checkpoint MCP/pg_bonsai06/runs/pg06_campaign/checkpoints/hierarchical_trm_d48.pt --n 8 --out runs/gdk_neural_receipts.json
pg06-gdk --checkpoint MCP/pg_bonsai06/runs/pg06_campaign/checkpoints/persistent_trm_ldt_mem_d48.pt --export-adapter-dir MCP/pg_bonsai06/runs/adapter_data --train-adapter --adapter-quant binary_ste --adapter-out MCP/pg_bonsai06/runs/adapter_training
pg06-gdk --checkpoint MCP/pg_bonsai06/runs/pg06_campaign/checkpoints/persistent_trm_ldt_mem_d48.pt --adapter MCP/pg_bonsai06/runs/adapter_training/persistent_trm_ldt_mem_d48_lora_binary_ste.pt --split test_locked --n 16 --out MCP/pg_bonsai06/runs/gdk_adapted_receipts.json
```
