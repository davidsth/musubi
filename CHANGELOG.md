# v0.28.6 — Verify formatting after applying it to same-repository PRs

- Removed the parallel stale-SHA formatting check for same-repository pull requests. The formatter now applies rustfmt, commits only changed Rust files, and runs a formatting check in the same job.
- Retained a read-only formatting check for fork pull requests; fork workflows receive no contents-write permission.
- Kept Ubuntu, Windows, and macOS test/release-build jobs independent of formatting.
- This corrects the race observed in run #163, where the formatter succeeded in updating the branch but the parallel check still examined the original unformatted event SHA.

# v0.28.5 — Apply formatting corrections on repository-owned pull requests

- Added a narrowly scoped formatter job for same-repository pull requests; it checks out the PR head branch, runs `cargo fmt --all`, and commits only Rust formatting changes back to that branch.
- Fork pull requests remain read-only and do not receive write permissions; their formatting check remains non-mutating.
- Platform tests/builds remain independent of formatting. No application or wire-protocol behavior changed.

# v0.28.4 — Fix activation compilation blockers

- Populate the allocation lease ID, coordinator node ID, and model digest in the activation stream test fixture after envelope v2 made these fields mandatory.
- Check replay-table capacity before taking a mutable entry borrow, avoiding the cross-platform Rust borrow-checker error while retaining fail-closed capacity behavior.
- No production wire format or transport behavior changed.

