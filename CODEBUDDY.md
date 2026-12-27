# CODEBUDDY.md — WorkBuddy / CodeBuddy Entrypoint

`AGENTS.md` in this repository root is the single source of truth for project architecture, commands, invariants, and mandatory rules.

Before editing, building, testing, or committing anything in `manga-remake-rs/`, read and strictly follow `AGENTS.md` (and its full companion rule files under `.agents/rules/`):
- **Coding & ROI**: `.agents/rules/coding-constraints.md`
- **Logging**: `.agents/rules/logging-integration.md`
- **Post-change health-test E2E**: `.agents/rules/health-test-smoke.md` (defaults to `测试图集/底图` & `测试图集/顶图`)
- **Commit & push after verified changes**: `.agents/rules/git-commit-push.md`
