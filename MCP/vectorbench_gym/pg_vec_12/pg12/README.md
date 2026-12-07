# PG-VEC-12: external-corpus admission and budgeted MCP smoke

Status: `EXTERNAL_CORPUS_BLOCKED_MCP_SMOKE_PASS`. PG11 parent ZIP SHA256 `616ee2053794c7ed20b9090d810523e6c3bfe5f3b9eb4bc3ac7bbeff58849a6b`; all nine inherited manifests (485 entries) verified, PG11 receipt audit byte-identical. CPU one Torch/BLAS thread, 4 GiB cgroup, sampled 2 GiB watchdogs for fixture and MCP server. No GPU or cloud job. Keep all inherited/derived checkpoint bytes private pending redistribution clearance.

## External corpus lane

Author source: https://github.com/allenai/scifact (Wadden et al., EMNLP 2020, https://aclanthology.org/2020.emnlp-main.609/). Original archive https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz; schema https://github.com/allenai/scifact/blob/master/doc/data.md. Original dataset is CC BY-NC 2.0 as documented at https://huggingface.co/datasets/allenai/scifact; review terms before use. Original validation claims have evidence annotations, unlike original test claims. BEIR SciFact is a different train/test packaging. PG12 converts original development claims only: positive documents are evidence entries with nonempty SUPPORT/CONTRADICT annotations; cited-only documents excluded. Claims lacking a positive are counted and excluded from retrieval evaluation. No test file read. Input and converted file hashes recorded; no upstream expected archive SHA256 available here. Retain archive digest and actual source version on acquiring host. No tuning from validation until a new protocol is declared. Do not distribute external text or labels with public Git.

All three direct download probes failed DNS: original S3 and Hugging Face curl exit 6, BEIR ZIP resolution timeout (exit 28). No external corpus obtained; no real-data score. The archived 96-document synthetic BEIR-layout fixture (four judged queries) is an execution check only. All four arms scored .75 nDCG and recall@10. Graph and both pairwise arms have one OOV fallback; three neural queries each, candidate recall and ceiling 1.0 conditional on neural eligibility (96 candidate budget equals fixture corpus size). 16 quality and 32 timing rows audited. Fixture build CPU .0077293 s, peak sampled RSS 375.699 MiB. Unit tests cover 17-term neural and 33-term graph fallback, both evidence labels and cited-only exclusion. Graph cap 32 known terms, neural cap 16, OOV/overlength fallback to inherited BM25 stable ordering; all-OOV ranks can be arbitrary zero-score ties, explicitly reported. Full query CPU includes query processing, graph/candidate computation and neural scoring; excludes startup, model loading, shared index build and judging. Shared graph-capable index used for all arms; lexical-only memory/time not isolated. No external latency extrapolation.

## MCP smoke

`pg12/episode.py`: newline JSON-RPC stdio subset of MCP protocol 2025-06-18, trusted evaluator config, tools describe/status/fit/evaluate/submit. Fixed BM25, graph, pairwise seeds 17/29 and train-selected scalar blend (five alpha values 0,.25,.5,.75,1). This is a constrained hyperparameter/family-search gym, not arbitrary agent code execution, native TRM training or RL training. Fit compares configured options on train roots; fixed families are scored without fitting weights. Development and hidden scores computed from disjoint roots. Hidden generated only at submit; one submission, aggregate only. Fixed public smoke roots 4601/4602/4603 are not a sealed confirmation cohort. Real hidden root config and evaluator process must be isolated from agent filesystem/network access; code is not a security sandbox. Deterministic budget cost 32 units per index root setup plus 32 per query-policy option per root. No equivalence to wall time; CPU and RSS recorded separately. Cached repeated fits/evals free; reserve hidden and first dev evaluation cost before fit, reject overspend before executing; submit requires a dev-scored candidate, closes episode before hidden scoring. Line and request caps (64 KiB, 128 requests). No reward beyond single aggregate nDCG. Initial integration failed because hidden cost was not reserved; failed receipt/transcript preserved in mcp_smoke_failed. Intermediate successful hidden-only reserve run preserved in mcp_smoke_pre_dev_reserve; final additionally reserves first dev cost, tests re-run. No selection/tuning from smoke submission.

Final live stdio smoke: 14 requests, 384/384 units (blend fit 192, dev evaluation 64, BM25 fit 64, submit 64). Selected alpha 1; train .4517043, dev .4706314, hidden .4679743. Repeated fit/eval cached, premature/duplicate submit rejected, additional over-budget graph fit rejected, closed evaluation rejected. Server sampled RSS 371.875 MiB, wall 3.977 s. Parent manifest checks, 29 tests passed and 1 inherited strict xfail (PG07 padding defect); independent audit recomputes fixture nDCG/recall/timings, validates model/source/data digests, verifies submission/budget and transcript/watchdog receipts. It does not rerun full model inference or certify isolation. Hosted CI unrun. Direct Git not available from container, public-safe source via connector. Full archive private.

## Run on network-enabled local machine

Use authorized private PG12 extraction, verify all ten *SHA256SUMS manifests. From archive root (Bash):

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest -q MCP/vectorbench_gym/test_pilot{04,05,06,07,08,09,10,11,12}.py
python -m pg12.audit12
python -m pg12.smoke_mcp --out runs/pg12_mcp_replay
# After confirming original SciFact license/terms:
mkdir -p datasets/scifact_release
curl -fL --retry 2 https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o datasets/scifact_release/data.tar.gz
sha256sum datasets/scifact_release/data.tar.gz > datasets/scifact_release/archive.sha256
python -c 'import tarfile; t=tarfile.open("datasets/scifact_release/data.tar.gz"); t.extractall("datasets/scifact_release",filter="data")'
python -m MCP.vectorbench_gym.pilot12 convert --source datasets/scifact_release/data --out datasets/scifact_dev
mkdir -p runs/pg12_external
python pg07/watch.py --log runs/pg12_external/smoke.log --receipt runs/pg12_external/smoke.watch.json -- python -m MCP.vectorbench_gym.pilot12 eval --folder datasets/scifact_dev --out runs/pg12_external/smoke.json --limit 8 --reps 2
# Inspect smoke RSS/fallback/quality; if within budget, full judged development lane:
python pg07/watch.py --log runs/pg12_external/dev.log --receipt runs/pg12_external/dev.watch.json -- python -m MCP.vectorbench_gym.pilot12 eval --folder datasets/scifact_dev --out runs/pg12_external/dev.json --limit 0 --reps 2
```

Watchdog samples RSS at 50 ms, hard ceiling needs cgroup/Docker. On 2 GiB breach preserve failure logs and profile block/index memory, only then consider larger RAM or cloud with user approval. Source overlay can be applied to verified PG11 archive preserving relative paths. Keep source, aggregate reports and checksums public-safe; do not commit datasets, checkpoints or protected files. Next: acquire and hash real corpus, record results before selecting any training changes; then consider independently sealed evaluator and broader MCP agent action space. No production or official VectorBench claim.
