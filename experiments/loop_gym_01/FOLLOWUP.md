# Exploratory follow-up after the initial screen

Two LDT passes removed rules but barely moved the neural completion rate.
At twelve total passes on depth 7, CGRT with MoLT and LDT beat the MoLT + LDT
single context, reversing the comparison at six. This suggests two checks.

1. Does the split budget (4+8) outperform either of its cheaper single contexts
   at 4 or 8 alone? Compare `cgrt+molt` with `molt` without lattice filtering.
2. Does changing LDT from two to six passes affect completion for MoLT,
   MoLT + RLT or CGRT + MoLT? Six passes can expose most of the seven-layer
   proof graph. On depth 4 the symbolic verifier can prune every dead rule.
   Report this extra symbolic work separately.

Reuse the development sample and fits to isolate changes. Verify the re-fit
weight digests and identical overlapping no-LDT outcomes. This follow-up
was selected after inspection, with no new independent units or confirmation.

```sh
python -m research_gym.loop_gym --out experiments/loop_gym_01/followup --workers 4 \
  --rounds 6 --budgets 4 6 8 12 --lean lean \
  --arms molt molt+ldt cgrt+molt cgrt+molt+ldt molt+rlt molt+ldt+rlt
```
