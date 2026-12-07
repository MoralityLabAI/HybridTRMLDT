# Complete PG-VEC-12 executable archive

The maintainer explicitly authorized public publication. This directory contains the exact 4,277,980-byte parent ZIP, split into fourteen lossless binary Git blobs to accommodate connector payload limits. All 14 returned blob SHA-1s matched the local chunks. Includes inherited source, checkpoints, receipts and test material from the original PG12 archive. No SciFact dataset is included. The original archive was checked for common secret patterns and sensitive filenames; no matches were found. This is not a comprehensive security audit.

From an updated checkout of research/pg-vec-04-local-pilot:

```bash
python3 MCP/vectorbench_gym/pg_vec_12/archive/reconstruct_bundle.py --out "$HOME/PG-VEC-12_completed_mcp_pilot.zip"
sha256sum "$HOME/PG-VEC-12_completed_mcp_pilot.zip"
```

The expected SHA-256 is 235f9269354a5eb7774cee300160c505d21300c89d1634c6ebf2bcccf8202256. Reconstruction checks every part, the full digest and ZIP CRC. Then use pg12/neon_run.sh and pg12/NEON_PROMPT.md from the same research branch. The original runner and report retain historical private-transfer language; this publication supersedes that instruction for this exact archive only. Keep any subsequently acquired SciFact data and secrets out of Git.

Previous offline preflight: 515 integrity checks, 29 passed and one inherited strict xfail, byte-identical receipt replay and live MCP smoke passed. External SciFact evaluation and hosted CI are unrun. No GPU or cloud authorization.
