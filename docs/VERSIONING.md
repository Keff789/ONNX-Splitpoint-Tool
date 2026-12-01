# Versioning policy

## Current release: 2.95.5

Package/GUI: `2.95.5`; build/workflow: `v2.95.5`; lineage: `v2.79`; build-contract version: `2`.
Changes per release are listed in [CHANGELOG.md](../CHANGELOG.md); the full notes of
earlier releases are in the git history (tag `archive/pre-cleanup-v2.95.5`).

## Changes before 3.0

- The public letter label may advance for a tested pre-3.0 campaign hotfix;
  each such label also receives a unique PEP-440 package patch version.
- Backward-compatible fixes after 2.75.0 use later package patch releases.
- Further material workflow additions use a later minor release.
- Letter labels remain provenance for this pre-3.0 campaign line and are not a
  substitute for the package version or workflow-contract identifier.

## 3.0.0 release gate

Version `3.0.0` is cut only when all of the following are true:

1. development and confirmatory-holdout model roles, model hashes, candidate
   universes, score-independent audit plans, fitted ranking models and
   prediction freezes are archived and verify;
2. the declared Native Split and matching Native Full paths pass runtime,
   interface and dataset-level task-quality gates;
3. final energy rows use measured completed work units, an exact command window,
   a calibrated physical scope, at least three repetitions and the declared
   confidence interval;
4. the frozen Standard and Final profiles pass hardware-independent acceptance
   tests and the selected hardware acceptance campaign;
5. the source archive is reproducible, hash-indexed and directly usable in an
   isolated environment;
6. no required final-campaign readiness check is deferred or failed.

Changing a predictor, adapter, filter, threshold, contract or workaround after
opening confirmatory-holdout outcomes creates a protocol amendment or new
protocol version and requires an untouched confirmation model where the change
could have adapted the method to those outcomes. The complete compatibility and
adapter-freeze procedure is defined in `docs/HOLDOUT_ADAPTER_PROTOCOL.md`.

