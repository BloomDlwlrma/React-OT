# AGENTS.md

Working guide for coding agents in this repository: `BloomDlwlrma/React-OT`, a fork of `deepprinciple/React-OT`.

## Agent skills

### Issue tracker

GitHub Issues on `BloomDlwlrma/React-OT`, driven with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage labels plus five `wayfinder:*` labels; Wayfinder tickets carry only `wayfinder:*`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Repository conventions

### Branches and pull requests

Branch flow: `subspec/*` -> PR -> `feat/bh-pilot` -> PR -> `dev` -> PR -> `main`.

- `main` tracks upstream `deepprinciple/React-OT`; `dev` is the integration branch; `feat/bh-pilot` is the active feature line.
- `subspec/*` branches are short-lived slices cut from `feat/bh-pilot` and merged back into it by PR.
- `research/*` branches are throwaway investigation notes: push them for reference, never open a PR for them, never merge them, and never reuse throwaway prototype code in production commits.
- Every PR into `feat/bh-pilot` requires an independent verifier audit against the locked issue spec before merge.

### GitHub CLI

This repository is a fork, so `gh` can resolve to the upstream parent. Always pass `--repo BloomDlwlrma/React-OT` to `gh` commands.

### Verification

Acceptance evidence comes from real-data runs only. Synthetic or mock smoke tests are never acceptance evidence.

### Git LFS and data hygiene

- Never commit files larger than 100 MiB directly to git.
- Never commit raw SDF/XYZ files or rebuildable caches.

### Public-repo privacy hygiene

This is a public repository. Never commit personal usernames, internal hostnames, or absolute home paths; use repo-relative paths in docs, code, configs, and commit messages.

### Tracked `__pycache__/*.pyc` and Windows NTFS case collisions

Upstream tracks `__pycache__/*.pyc` files, including a case-colliding pair: `reactot/__pycache__/service_OT.cpython-310.pyc` and `reactot/__pycache__/service_ot.cpython-310.pyc`. On Windows NTFS the two names collide and one shows up as locally modified.

- Never run `git add -A` or `git add .`; stage only the files you explicitly changed.
- Leave `__pycache__` changes alone: do not delete, restore, or commit them. Untracking them is deferred to a dedicated chore PR.
