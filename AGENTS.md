# AGENTS.md

Operating rules for AI agents working in this repository. House rules, dev
setup and the docs policy live in [CONTRIBUTING.md](CONTRIBUTING.md); this
file is the operational version: how to commit and describe changes, which
docs to update, and what to run before opening a pull request.

## Commits and pull request titles

- Subject: `<area>: <what>`, imperative, 72 characters or fewer. Areas in
  use: the release version for shipped changes (`0.6.7: ...`), plus
  `docs:`, `fix:` and `chore:`. The `(#NN)` suffix on commits on `main` is
  added by the squash merge; never type it yourself.
- Body (when needed): what changed and why, durable technical detail only.
- Never write: local test-run narration or counts ("336 passed"), ephemeral
  state ("at ship time", "fresh prod ring", branch hashes), or real
  machine names, IPs or hostnames. Use `gpu-box-1`, `192.0.2.x` examples.
- Verification evidence belongs in the pull request description, phrased
  durably (what was measured, before/after), not in the commit message.

## Pull request description

Fill in `.github/pull_request_template.md`. For behaviour changes add root
cause, the fix, and verification with concrete numbers. List anything you
could not verify instead of guessing.

## Documentation routing

Docs describe the code. Update the matching page in the same PR as the
change:

| Change | Update |
| --- | --- |
| Config key or env var (new, renamed, default changed) | `docs/config-reference.md` |
| Route, header, error, auth or streaming behaviour | `docs/api.md` |
| Routing, learning, queue or stickiness behaviour | `docs/concepts.md` |
| Dashboard panel or KPI | `docs/dashboard.md` |
| Backend contract or engine notes | `docs/backends.md` |
| Deployment, upgrade, backup or security | `docs/operations.md` |
| New failure mode | `docs/troubleshooting.md` |
| New term | `docs/glossary.md` |
| User-visible feature | `README.md` |
| Any release | `CHANGELOG.md` and the version in `wp/__init__.py` |

Every claim about a default, key or endpoint must be verified against the
code or by running it. If you cannot verify it, leave it out and list it
in the PR description.

## Checks before opening a PR

- `python -m pytest -q` must pass (required CI check).
- `python scripts/docs_coverage.py` must list no undocumented config keys
  or routes (report-only script).
- Code samples in touched docs stay copy-pasteable and use placeholders
  (`192.168.1.x`, `YOUR_API_KEY`).

## Releases

- Fixes ship as patch releases: version bump plus CHANGELOG entry in the
  same PR as the fix.
- A `v*` tag pushed after merge drives the release workflow (build, push,
  GitHub Release); `-rc` tags skip `:latest`.

## Hard rules

- `main` is protected: never push to it directly, never force-push. Every
  change lands through a pull request.
- No secrets, no personal data. No new dependencies beyond the three
  pinned packages (starlette, uvicorn, httpx). Python 3.12+, ASCII-only
  source.
