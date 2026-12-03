# Workflow

1. Every piece of work starts as a GitHub Issue (use the templates), with a label and a milestone.
2. Branch from `main`: `feature/<issue-number>-<short-name>` (for example `feature/3-grain-size-otsu`).
3. Commit small, with prefixes: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`.
4. Open a pull request that says `Closes #<n>`, includes result numbers or screenshots, and ticks the checklist.
5. Squash-merge. `main` must always run.

Rules for research integrity: every number in the README comes from a logged experiment in `docs/experiments_log.md` with its config and seed. Negative results are logged too.
