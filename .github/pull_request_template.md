# Pull request

## What and why

<!-- one paragraph: the change, the reason, any issue link -->

## Checklist

- [ ] `python -m pytest -q` passes
- [ ] Docs updated if config keys, API/headers or dashboard UI changed
      (`docs/` + README; run `python scripts/docs_coverage.py` to see
      undocumented keys/routes)
- [ ] No secrets or personal data in committed files
- [ ] Focused change; linear history (rebases onto `main`)
- [ ] Commit message and PR title follow the conventions in
      `CONTRIBUTING.md` (agents: `AGENTS.md`)
