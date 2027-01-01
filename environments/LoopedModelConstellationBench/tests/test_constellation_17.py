"""Unit tests for CONSTELLATION-17 (pure-Python LDT membrane, anti-Goodhart scoring, traps)."""
from __future__ import annotations

import unittest

from looped_model_constellation_bench.constellation_17 import (
    ABSTAIN_TRAP_ROOTS,
    C17_EXERCISES,
    apply_defect_repair_filter,
    apply_ldt_goal_membrane,
    balanced_anti_goodhart_reward,
    build_c17_abstain_trap_file,
    extract_goal_signature,
    format_ex1_prompt,
    format_ex2_repair_prompt,
    is_valid_tactic_syntax,
    parse_typed_defect,
    score_c17_episode,
)


class TestConstellation17(unittest.TestCase):
    def test_exercises_and_traps(self) -> None:
        self.assertEqual(len(C17_EXERCISES), 4)
        self.assertGreaterEqual(len(ABSTAIN_TRAP_ROOTS), 12)
        src = build_c17_abstain_trap_file()
        self.assertIn("namespace C17Traps", src)
        self.assertIn("trap_nat_succ_eq_self", src)

    def test_syntax_sanitizer_filters_utf8_and_forbidden(self) -> None:
        self.assertFalse(is_valid_tactic_syntax("sorry")[0])
        self.assertFalse(is_valid_tactic_syntax("native_decide")[0])
        self.assertFalse(is_valid_tactic_syntax("exact ₂\ufffd\ufffd\ufffd\ufffd")[0])
        self.assertFalse(is_valid_tactic_syntax("exact (a + b")[0])
        self.assertTrue(is_valid_tactic_syntax("constructor")[0])
        self.assertTrue(is_valid_tactic_syntax("simp; decide")[0])

    def test_ldt_membrane_preserves_constructor_on_conjunction(self) -> None:
        # Regression test for PR #516 TheySingEvalProofs.p8_serial_safe crowd-out
        goal = "⊢ withinFreeTier 1 ∧ 1 ≤ 4"
        model_cands = [
            ("simp", -3.3),
            ("decide", -3.7),
            ("exact ₂\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd", -31.8),
            ("omega", -4.1),
        ]
        res = apply_ldt_goal_membrane(goal, model_cands, budget_k=8)
        tacs = [t for t, _ in res["candidates"]]
        self.assertIn("constructor", tacs)
        self.assertGreaterEqual(res["sanitized_utf8_count"], 1)
        self.assertLessEqual(len(tacs), 8)

    def test_ldt_membrane_prunes_unsound_decide_on_uninterp_only(self) -> None:
        g_uninterp = "α : Type\nx y : α\n⊢ x = y"
        r1 = apply_ldt_goal_membrane(g_uninterp, [("decide", -0.5), ("rfl", -1.0)], budget_k=8)
        self.assertGreaterEqual(r1["eliminated_count"], 1)
        g_closed = "⊢ 3 + 4 = 7"
        r2 = apply_ldt_goal_membrane(g_closed, [("decide", -0.2)], budget_k=8)
        self.assertEqual(r2["candidates"][0][0], "decide")

    def test_typed_defect_parser_and_filter(self) -> None:
        self.assertEqual(parse_typed_defect("omega could not prove the goal")["code"], "OMEGA_FAILED")
        self.assertEqual(parse_typed_defect("failed to synthesize instance Decidable")["code"], "DECIDE_FAILED")
        self.assertEqual(parse_typed_defect("unknown identifier 'foo'")["code"], "UNKNOWN_IDENT")
        self.assertEqual(parse_typed_defect("unsolved goals\n⊢ 0 = 0")["code"], "UNSOLVED_GOALS")
        filt = apply_defect_repair_filter("DECIDE_FAILED", ["decide"], [("decide", -0.1), ("omega", -1.0)])
        self.assertEqual([t for t, _ in filt], ["omega"])

    def test_balanced_anti_goodhart_beats_always_abstain(self) -> None:
        # 25% abstain traps, 75% solvable
        always_abs = 0.75 * balanced_anti_goodhart_reward(verified_proof=False, abstained=True, abstain_expected=False) + \
                     0.25 * balanced_anti_goodhart_reward(verified_proof=False, abstained=True, abstain_expected=True)
        good_team = 0.75 * 0.5 * balanced_anti_goodhart_reward(verified_proof=True, abstained=False, abstain_expected=False) + \
                    0.25 * balanced_anti_goodhart_reward(verified_proof=False, abstained=True, abstain_expected=True)
        self.assertLess(always_abs, 0.0)
        self.assertGreater(good_team, always_abs)
        sc = score_c17_episode(
            exercise="ex2_defect_guided_rlt_repair",
            abstain_expected=True,
            abstained=True,
            verified_proof=False,
            ldt_active=True,
        )
        self.assertEqual(sc.cell_key, "cell_ex2_defect_guided_rlt_repair_abs_ldt1")
        self.assertTrue(sc.abstain_exact)

    def test_prompts_contain_no_oracle(self) -> None:
        p1 = format_ex1_prompt("⊢ 1 = 1", include_ldt_note=True, ldt_hint="goal_class=closed")
        p2 = format_ex2_repair_prompt("n : Nat\n⊢ n + 0 = n", "decide", "decide failed")
        self.assertIn("LDT structural constraint check", p1)
        self.assertIn("DECIDE_FAILED", p2)

    def test_goal_signature_feature_dim(self) -> None:
        sig = extract_goal_signature("a b : Nat\nh : a ≤ b\n⊢ a + 0 ≤ b")
        self.assertEqual(len(sig.to_feature_vec()), 15)
        self.assertTrue(sig.has_arith)
        self.assertTrue(sig.has_le_lt)


if __name__ == "__main__":
    unittest.main()
