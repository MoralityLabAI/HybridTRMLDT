# Skill — rank Horn proof branches with a reversible RLT adapter

## Trigger

Use for a bounded, synthetic Horn proof search in the loop gym. The caller
requests a ranking of valid rule applications. This is a research skill.
The base RLT remains the default.

## Objective

Find a replayable proof within the supplied search budget without giving a
learned score the authority to delete a rule.

## Required inputs

A topologically ordered `research_gym.loop_gym.horn.Graph` with nullary,
unary or binary rules and distinct premise slots, plus a compatible model
bundle. The pilot used the gym's layered generator, three competing root
actions and an RLT budget of six. Use the host's fallback for other domains.
No oracle labels, countermodels, latent traces or proof terms are model inputs.

## Action schema

`branch_skill.rank(bundle, graph, enable=False)` returns one nonnegative
cost per rule in graph order, the model digest and an activation flag.
Lower cost has higher priority. The host determines which actions are legal.
The CLI prints the root ranking and the host's replay result.

## Procedure

1. Load the frozen scorer, checking its digest. In an explicitly enabled
   development run, materialize the bounded tied projection update and
   check the adapted digest. Reject an incompatible bundle.
2. Score the graph in one K=6 trajectory. Return priorities to the host.
3. The host expands the cheapest candidate proof path. A missing proof
   within the cap is an abstention. The host owns every hard decision.

## Verifier contract

Python replays every reported path against the ordered subgoals. In the
study, Lean independently checked all distinct successful evaluation terms.
The demonstration CLI performs Python replay only. Its result cannot act
as a new training certificate. Infusion requires a separately generated
batch and a successful Lean run.

## Termination and rollback

Stop at a verified solution or the expansion cap. Disable the adapter by
omitting `--enable`. The stored base is unchanged. Keep the adapter opt-in
until an independent transfer and retention study justifies adoption.

## Examples

These two seed-17 examples were selected after evaluation to show both
directions of change. Compare each command with and without `--enable`.

```sh
python -m experiments.loop_gym_02.branch_skill --root infusion01/deep/27/0 --enable
python -m experiments.loop_gym_02.branch_skill --root infusion01/deep/61/0 --enable
```

On problem 27 the adapter found a proof in eight expansions where the base
exhausted fifteen. On problem 61 the base solved in fifteen and the adapter
exhausted the budget. In both cases the top-ranked root action stayed the
same. Search also depends on priority differences deeper in the tree.
