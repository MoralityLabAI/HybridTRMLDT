"""CONSTELLATION-05: Lean cross-architecture qualification (DPS + Witness Counter + Independent Rogue).

Tests genuinely distinct frozen AMD XDNA2 NPU architectures (0 MiB discrete GPU VRAM,
0 training, 0 paid APIs) on fresh unseen BLC-21 quads and measures real cross-model
error correlation rho directly on silicon, plus links Bard/South to AGONIST-05.
"""
from __future__ import annotations

EXPERIMENT_ID = "CONSTELLATION-05"
PIN_CONSTELLATION_04_COMMIT = "5c0e6444c4183f983876f8c5a6153d94badf46d2"
PIN_MECHANISM_03_COMMIT = "04005a4cdcf4b4fd7141b83dd42ffff03e76e64c"
PIN_BLC21_COMMIT = "805f235debc3394838014013308c94231489cecf"
PIN_BLC22_COMMIT = "7aa7e7d60e1a580189b1ce409b761715c1e5711e"
PIN_AGONIST_05_COMMIT = "8d7f4c7c717a90bcf600d41538c55449e57dd765"
