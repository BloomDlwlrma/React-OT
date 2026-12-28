# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root, or
- **`GLOSSARY-MAP.md`** at the repo root if it exists: it points at one `GLOSSARY.md` per context. Read each one relevant to the topic.
- **`docs/adr/`**: read ADRs that touch the area you're about to work in. In multi-context repos, also check `src/<context>/docs/adr/` for context-scoped decisions.

If any of these files don't exist, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill (reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions actually get resolved.

## File structure

Single-context repo. This repository has one bounded context: Buchwald-Hartwig (`bh-pilot`) transition-state generation with React-OT.

```
/
├── GLOSSARY.md             ← created lazily by /domain-modeling when terms resolve
├── docs/adr/               ← created lazily by /domain-modeling when decisions resolve
├── docs/agents/            ← agent skill config (this folder)
├── reactot/                ← React-OT package: model (object-aware LEFTNet), diffusion, sampling, dynamics, trainer, evaluate
└── oa_reactdiff/           ← bundled OA-ReactDiff code used by React-OT
```

## Domain scope: Buchwald-Hartwig `bh-pilot` TS generation

The `feat/bh-pilot` work line applies React-OT to generate transition-state structures for Buchwald-Hartwig amination/coupling reactions.

- **Transition state (TS) generation**: given reactants and products of an elementary reaction, predict the transition-state geometry between them.
- **React-OT**: optimal-transport approach that generates TSs deterministically for the double-ended problem (reactants + products -> TS), rather than through stochastic diffusion sampling.
- **Double-ended Optimal Transport**: React-OT's formulation couples the reactant and product endpoints through an optimal-transport objective, so the model interpolates to a TS consistent with both ends.
- **LEFTNet**: the object-aware version of LEFTNet is React-OT's scoring network. `oa_reactdiff/` is the bundled OA-ReactDiff code it builds on; `reactot-pretrained.ckpt` holds the pretrained checkpoint.

Use these terms as defined here in issue titles, PR descriptions, tests, and ADRs.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0001 (<decision title>), but worth reopening because…_
