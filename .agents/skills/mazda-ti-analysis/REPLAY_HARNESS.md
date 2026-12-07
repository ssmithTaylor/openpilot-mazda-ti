# Historical Fixed-Motion Replay & Evidence Qualification Harness (`tools/mazda_ti`)

Use this reference when running deterministic fixed-motion replay, batch assessment, diagnostic identity audits, or historical FrogPilot/MoreTore corpus comparisons in `F:\repos\openpilot-mazda-ti`.

## Storage & Data Roots
- Read [the storage workflow](../../../tools/mazda_ti/STORAGE.md) before every replay, batch, large test run, or artifact cleanup. Write bulky outputs/cache/test scratch to explicitly owned disposable space on `C:` temp; retain compact findings, failure records, and reproduction inputs long term. Check actual free space after cleanup and mark pruned summaries as requiring full-bundle reconstruction before verification or release qualification.
- On Windows, resolve `.ti-local/raw` and reparse-point/junction data roots to their real targets before declaring any route absent.

## Policy, Canaries & Evidence Boundaries
- Declare [the assessment policy](../../../docs/mazda-assessment-policy.md) before a new assessment batch: separate software invariants (exact baseline reproduction), experiment promises, command diagnostics, and physical outcomes. Preserve missing evidence as unavailable and retain required scenarios in the denominator.
- Follow [the assessment remediation contract](../../../docs/mazda-assessment-remediation.md) when repairing evaluator/scorer defects; preserve old reports and version corrected scorers explicitly.
- Follow [the source-to-report canary](../../../docs/mazda-experiment-canary.md) before corpus dispatch: exercise the real producer, intended scorer, and report with source/runtime-bound receipts.
- Follow [the physical evidence boundary](../../../docs/mazda-physical-evidence.md): fixed-motion replay keeps candidate clearance, catches, settling, and comfort `not_measured`. Candidate handling requires an observed drive or a qualified responsive closed-loop model (`VirtualCX5World`).

## Deterministic Replay & Audits
- Read [the tool guide](../../../tools/mazda_ti/README.md) before preparing a replay or comparing integration traces.
- **Fresh-session qualification:** follow [the fresh-session guide](../../../tools/mazda_ti/FRESH_SESSION.md) (new interpreter/root, byte-identical relocated fixtures, cold all-miss, warm all-hit, partial-corrupt `mixed` reuse, and separate `full_process_transition` runtime boundary).
- **Diagnostics & identity audits:** read [the field and identity guide](../../../tools/mazda_ti/DIAGNOSTICS.md). Run `python -m tools.mazda_ti.audit_diagnostics` before interpreting a new instrumented drive; preserve previous-apply alignment and segment boundaries. A zero diagnostic version means absent; inactive fields are not measured zeros.
- **Measurement & lane context:** run `tools.mazda_ti.audit_measurement` for angle-vs-yaw checks (gross right-positive, no optimized lag or `sqrt(N)` reduction) and `python -m tools.mazda_ti.audit_lane_context` for lane-confidence loss.
- **Integration equivalence:** run `tools/mazda_ti/verify_replay.py` with reference prefix, integrated prefix, source lock, and monotonic window (`4096` allowance is solely the lane-release log flag).
- **Sampling sensitivity:** run [the four-bundle sampling-sensitivity check](../../../tools/mazda_ti/SAMPLING_SENSITIVITY.md) (earliest vs. latest receipt histories across original baseline, equivalent-current control, and candidate arms).
- **Candidate attribution & feedback seams:** when candidate source differs from historical recorded source, require an explicitly simulated equivalent-control arm validated by `candidate_attribution`. Use `RecordedTiFeedback` and `PreviousAppliedFeedback` strictly causally (null = unavailable, never derive current-cycle feedback from a post-update send).
- **Component traces & ablations:** follow [the component-trace workflow](../../../tools/mazda_ti/INSTRUMENTED_EVALUATION.md) and [the scenario guide](../../../tools/mazda_ti/SCENARIOS.md). For restoration scoring, follow [the versioned episode contract](../../../docs/mazda-scorer-remediation.md) and `tools/mazda_ti/event_metrics.py`.
- **Corpus & mechanism audits:** `tools/mazda_ti/feature_intersection_audit.py` (intersection audit only), `tools/mazda_ti/closed_loop_id_audit.py` (strictly causal predictors, leave-case-out folds), `tools/mazda_ti/plan_feedback_audit.py` (descriptive lag/Welch checks), `tools/mazda_ti/rider_review.py` (source-locked clip & explicit rider labels), and [geographic matching](../../../tools/mazda_ti/GEOGRAPHIC_MATCH.md).
- **Legacy migration & stock fallback:** use `switch_controller` migration when older controllers lack newer observer/release state; keep independent TI (`±600`) and stock (`±308` physical, `600` normalized) limiter histories explicit.
