# STABLE-ERASE 08–12: evidence-scoped memory and learned recurrence

Follow-up to SE07. Five CPU experiments executed; source and raw receipts are in the conversation archive stable-erase-08-12.zip. This report records the aggregate receipts and source hashes; it does not contain the five standalone experiment scripts.

| Stage | Results |
|---|---|
| SE08 | 3024 checkpoints, 504 trajectories. Scoped certificate plus cue: 330/384 legitimate admissions, 0 false admissions, 387 checks over 98688 events in sound-issuer fixture. Proof-only: 315 true, 2292 false. Scoped-only with issuer fault: 315 true, 81 false. |
| SE09 | 360 abstract queue simulations. Invalid-candidate bursts: cap-two postcheck 20/256 legitimate admissions, preauth 245/256. Legitimate bursts: preauth cap-two 64/256, cap-eight 249/256. Four million negative draws, dual independent faults 7 joint false, common faults 3974. |
| SE10 | 3024 records, 144 width/seed/load/contamination roots. Width64/load32/four nuisance writes/noise.25, 2048 byte durable cap: INT8 nearest and guarded-ID caches 100% old and new recall, dense FP32 17.97% old and 79.69% new. FIFO evicts old items when over capacity. |
| SE11 | 576 records. Heldout random-key unsupported acceptance .0434% with score-margin gate; confusable keys 66.67%. Authenticated identity only: 0 unsupported returns, ~70% correct recall (trusted identity is correct by construction). |
| SE12 | 16 trained toy networks, four seeds x four gate arms, 48 AdamW steps, horizon 24 training and 1024 evaluation. Aligned residual write MSE .044788 vs asymmetric .052345; recall .842814 vs .840373; mean state norm 2.126 vs 2.907. Asymmetric 256/256 expansive keys, other arms 0/256 with tolerance 1e-6. No tested trained two-operator pair exhibited exponential growth. |

Measured experiment wall seconds: SE08 6.303, SE09 .403, SE10 2.068, SE11 .287, SE12 9.304. CPU only. Synthetic, exploratory development roots, shared seeds across widths. No language model checkpoint or paid inference.

Source SHA256 (conversation archive):
- certified.py: 6c06826b8376778b593235b00391c5f572595abe77bb4e72a7b569955db155dc
- queue_audit.py: f673e20f5468db9c0eb8a308089c20b4d98b339fb4cedefc17cfab872a26256f
- cache.py: 19aa567444df8fb39ed807fd761a67a0dd1079830d59f539dab4bbc63b6240c5
- retrieval.py: eed6dc77bb92f0f876ad06352f955827071ed99471fd6948c40b58161c1478fe
- train_gate.py: 7459d56d6b1a1c9cc7c9e83b24b50e5277c1956c44d55659a78041f9a064907cf5f
- se07_reference.py: e5568215e4b1714a9bf4f0a6fe74fff129589d90afa17fbb746cd98a51feeb44

## Architecture and qualification

For unit key k and c=sum b_i k_i² in [0,1], write S'=S+c k(v-kᵀS)ᵀ. Put x=kᵀS. The exact energy change is c(||v||²-||x||²)-c(1-c)||v-x||². Consequently E_T<=E_0+M sum c_t when squared value norm <=M. This is an analytic result, not a newly compiled Lean theorem. Frozen-trace replay is conditional on recorded gates/keys; a state-dependent nonlinear model requires a full trajectory Jacobian.

DataGoblin [PR #225](https://github.com/MoralityLabAI/DataGoblin/pull/225) provides offline read-only replay and aligned delta candidates. Five local pytest tests passed (768 singular-value comparisons, 256 energy identities, extreme state scales and exact switched witness). Ruff/full repo CI not run locally. Actual checkpoint integration remains blocked on operator-owned native checkpoints. Keep existing ResearchMembrane authorization; hash consistency alone is not authentication. Durable discrete facts favor a scoped compact record store, private latent recurrence favors aligned residual writes. Approximate lookup is candidate discovery, never trusted identity. Scoped proof and independent authorization are separate; fixture key is public, never deploy it. Authentication prior to expensive verification reduces invalid queue congestion, while valid bursts require capacity/backpressure. Common-mode issuer faults require evidence independence; observed zero errors does not establish a population error bound.

SE10 cap counts durable arrays/ring bookkeeping, not Python overhead. SE09 abstracts service times. SE11 identity fixture is privileged. SE12 uses CPU toy models, rescaled erase-only propagation, and no raw long-horizon overflow claim.

Native follow-up: exact 64-write warm state, raw-dtype vs scaled replay, pass/layer/head telemetry, train/eval parity and held-out retention under matched compute. LoopedTransformers full JVP/VJP cumulative gains (including pass 3/4); BPD source-only stability routing versus uniform/shuffled/gradient controls; SelfModels shared-norm switching and reward under independent authority stress. No changes to those live models.
