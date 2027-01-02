## 变更说明 / Summary

<!-- 简要说明本次 PR 解决的问题或新增的能力，以及涉及的核心模块。 -->

## 自检清单 / Checklist

- [ ] `.\.venv\Scripts\python.exe -m pytest` 全量通过
- [ ] `ruff check src tests packaging tools` 零警告/零错误
- [ ] `packaging/audit.py` 的 `audit_production_sources("src")` 通过（无 `subprocess` / 测试或开发期依赖泄露）
- [ ] 已同步更新相关文档或 `CHANGELOG.md`（如涉及用户可见行为或配置变更）
