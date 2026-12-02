# Augur code-review fixes design

## Intent

Fix every confirmed correctness and contract issue found in the whole-project review, and make the previously implicit persistence and bounded-state guarantees real. The work is for Augur's downstream consumers, which rely on reproducible numerical results, online model state, and safe long-running operation.

## Goals

- Correct the reproduced numerical, averaging, scoring, pooling, and boundary bugs without changing valid existing results except where the previous result was wrong.
- Add focused regression tests for every finding, including the exact counterexamples from the review and broader invariant checks where useful.
- Make dynamic online state round-trip through EDN without a separate conversion API.
- Make standalone online calibration bounded by an explicit caller-supplied key cap.
- Preserve Augur's dependency-free, deterministic, pure-Jolt design.
- Run the complete test suite, review the resulting diff, and correct any regressions before opening a PR.

## Non-goals and anti-goals

- No general redesign of the statistical models or replacement of documented approximations unrelated to the confirmed findings.
- No new dependencies, IO, clocks, atoms, logging, or ambient randomness.
- No performance rewrite. Performance-sensitive implementations may be adjusted when needed, but correctness and contract compliance come first.
- No silent calibration-key eviction or data loss.
- No normalization of invalid fully specified averaging priors behind the caller's back.
- No unrelated cleanup or changes to generated files, build configuration, or release versioning.

## Constraints

- Plain Jolt and the existing project toolchain only.
- Public persisted state is maps, vectors, numbers, booleans, keywords, strings, and other EDN values, not primitive arrays or tagged objects.
- Tuning values remain caller-supplied. Only numerical tolerances and iteration limits may retain built-in values.
- Behavior remains deterministic for identical state, inputs, and seed.
- The existing tests must pass, with updates only where the intended contract has changed.
- The selected approach explicitly permits breaking changes for dynamic online state and standalone calibration configuration.

## Approaches considered

### Compatible additions

Add dynamic `->state`/`<-state` conversions and a separate bounded calibration API while preserving all current callers. This minimizes migration work but leaves two state models and two calibration contracts to maintain.

### Breaking contract cleanup — selected

Make dynamic online state EDN-native and require bounded standalone calibration directly in the existing APIs. This gives consumers one consistent contract and matches the project's stated design rules. Callers that access dynamic arrays directly or construct calibration options without a key cap will need to migrate.

### Bugfixes only

Defer the two design fixes. This would be smaller, but it would leave confirmed violations of the project's persistence and bounded-state requirements unresolved.

## Implementation design

### 1. Concentrated beta comparisons

Replace the fixed 200-node Gauss-Legendre integration in `augur.beta/prob-greater` with a dependency-free method that remains accurate when either posterior is sharply concentrated near zero or one. The implementation must use stable log-density calculations and must not merely increase the fixed node count.

Regression coverage:

- The review's `Beta(1e6, 1)` versus `Beta(1, 1e6)` counterexample.
- Symmetry: `P(A > B) + P(B > A)` is approximately one for continuous beta posteriors.
- Extreme shapes in either direction, moderate shapes already covered by reference tests, and finite results in `[0, 1]`.

The exact numerical algorithm is left to the builder, but its error behavior must be tested rather than assumed.

### 2. Dynamic averaging evidence and weights

Centralize period-row classification in `step-averaged` as `{:all ... :scored ... :learned ...}` or an equivalent single mechanism shared by posterior, evidence, stack, and synthesis policies.

- `:evidence false` rows teach member models but do not alter any averaging weights or synthesis calibration. Behavior must match an empty scored period while member models still learn the rows.
- `:learn false` rows continue to score for weights without being learned by member models. They do update synthesis calibration because that state implements the averaging weights; it is not a member model. This is a design call made during the builder check, and its behavior must be tested explicitly.
- Evidence-weighted linear models use `linear-step` for stored sequential evidence, matching the public `evidence` result and posterior averaging.
- A fully specified `:prior` whose shares do not sum to one is rejected with an informative exception. Priors with unnamed models continue to assign the remaining share as documented. Invalid negative or over-one shares remain rejected.
- Averaged Poisson `log-score` computes the weighted log-sum-exp of member predictive probabilities, including each member's predictive uncertainty, rather than scoring one Poisson at the averaged mean.

Regression coverage includes every weighting rule, both row flags, linear sequential evidence, initial prediction normalization, and the exact two-component Poisson mixture counterexample.

### 3. EDN-native dynamic state

Change public dynamic model state so `:m`, `:c`, and `:sv` are vectors rather than primitive arrays. Convert to fresh primitive arrays only inside numerical update operations where needed. Averaged and synthesis states must inherit the same guarantee, including nested member models and issued states.

After construction and after multiple updates, `(= state (clojure.edn/read-string (pr-str state)))` must hold for logistic, Poisson, linear, pooled, grouped, and averaged models. Existing array-oriented tests and helpers must be migrated to the new public representation. Numerical results must remain unchanged apart from the confirmed bug fixes.

### 4. Bounded standalone calibration

Require a positive integer `:max-keys` in the options used by standalone `augur.calibrate/learn`. A batch may not cause the table to exceed that cap. Overflow throws an informative exception instead of silently evicting or folding calibration history. Decay work is therefore bounded by the caller's cap.

Do not invent a shipped cap in `cal/defaults`; callers provide the value appropriate to their keyspace. Update documentation and all standalone callers/tests. The ledger creates a single-key calibration table per resolution and can supply `:max-keys 1` internally, preserving its existing external options and per-key behavior.

Regression coverage includes the cap boundary, overflow, empty decay batches, EDN round-trips, and the ledger's existing behavior.

### 5. Tie-safe scoring and calibration

- `calibrate/isotonic-map`: group identical forecast probabilities before isotonic regression, using weighted outcome rates so every duplicate receives one fitted value independent of row order.
- `score/avg-precision`: process all rows tied at a score threshold together and accumulate precision at each distinct threshold.
- `score/matched-concordance`: handle equally close non-events at the `k` cutoff without depending on input order, using all tied candidates or fractional weights consistently with the library's other tie handling.

Add permutation tests and the exact review counterexamples.

### 6. Paired ledger benchmark skill

Store model and benchmark scores for the same benchmark-specific observation set and decay clock. When a benchmark is absent from a forecast, neither side of that benchmark's paired sums is updated. Skill is computed only from those paired sums.

Preserve useful existing state where practical, but do not retain a fallback that silently computes unmatched skill. If old persisted entries cannot produce a valid paired value, report the limitation explicitly or return no skill for those entries. Add missing, changing, newly introduced, and forgetting benchmark cases.

### 7. Valid linear-pool weights

Ensure EM and SQUAREM return finite, nonnegative weights summing to one for valid probability inputs, including exact zero and one forecasts. Zero-likelihood rows must not leave an unnormalized accumulator or a zero SQUAREM normalization. If a case has no meaningful finite optimum, either preserve a normalized current weight vector or throw an informative exception; never return invalid weights silently.

Add exact `0/1`, impossible-outcome, mixed possible/impossible, and ordinary-case tests.

### 8. Statistical boundary handling

- `ftest/christoffersen`: guard both transition-rate denominators and return the appropriate degenerate result for all-zero, all-one, empty, and constant sequences without division by zero.
- `special/phi`: return the standard limits at positive and negative infinity.
- `special/phi-inv`: return negative and positive infinity at probabilities zero and one, while preserving existing interior accuracy.

## Test and verification strategy

Use test-driven, focused regression tests beside the existing namespace tests. Run targeted tests during implementation, then the full `jolt -A:test -M` suite. Exercise the original review counterexamples directly against the final files, not only through new tests. Run Jolt diagnostics on changed files and inspect the final diff for accidental changes, stale documentation, or temporary instrumentation.

## Review and delivery

Commit the design and implementation on `fix/code-review-findings`. Have Samizdat implement the work with the configured default model, then perform an independent code review and any required follow-up fixes. Once the full suite and review are clean, push the branch and open a pull request describing the fixes, breaking migrations, and verification.

## Appendix: exact review counterexamples

These are the reproduced findings that the implementation and final verification must cover:

- Concentrated beta comparison: `A = {:a 1e6 :b 1.0}`, `B = {:a 1.0 :b 1e6}` currently gives `P(A>B) = 2.2171299980001904e-14` and `P(B>A) = 0.0`; the first should be effectively one and the probabilities should be complementary.
- Evidence flags: equal initial weights `{:a 0.5 :b 0.5}` with `:forget 1.0` and one `{:x [1.0] :y true :evidence false}` row become `{:a 0.4362438989366553 :b 0.5637561010633446}` under `{:rule :stack :rate 0.5 :floor 0.0}` and `{:a 0.3853247307883089 :b 0.614675269211691}` under `{:rule :synth :discount 1.0 :var 1.0}`. Member models are logistic with means `0.0` and `2.0`, variance `1.0`, and discount `1.0`.
- Linear evidence: two linear models with means `0.0` and `1.0`, variance `1.0`, discount `1.0`, and rows `[0.0 0.0 1.0 0.0]` at `x = [1.0]` give public evidence `{:a -4.851327462622927 :b -5.353004201278305}` but store `{:a -6.370679012625656 :b -7.181609228841985}`.
- Fully specified prior: logistic models with means `0.0` and `2.0`, zero variance, and `:prior {:a 0.2 :b 0.2}` give total weight `0.4` and prediction `0.27615941559557644` instead of normalized `0.6903985389889411`.
- Averaged Poisson: equal-weight models with means `0.0` and `1.0`, zero variance, and outcome zero give `-1.8591409142295217`; the exact mixture log probability is `-1.5281633245672`.
- Isotonic ties: `isotonic-map` over `[0.5 0.5]` and `[false true]` returns `1.0` at `0.5`; reversing the outcomes returns `0.5`. Both should return the tied outcome rate `0.5`.
- Average precision: scores `[0.5 0.5]` with labels `[true false]` returns `1.0`; labels `[false true]` returns `0.5`. The tie-aware result is `0.5` in both orders.
- Ledger pairing: forecasts `p = 0.9` with outcomes `true` then `false`, with benchmark `b = 0.5` only on the first, give skill `-2.2800000000000002`; the first forecast's matched skill is `1 - 0.01/0.25 = 0.96`.
- Pool boundary: both pool-weight functions return `[0.0]` for probabilities `[[0.0]]`, outcomes `[true]`, and weights `[1.0]`.
- Dynamic persistence: reading a printed dynamic logistic state with `clojure.edn/read-string` fails with `No reader function for tag object`.
- Matched concordance: one event with model/benchmark probabilities `0.5/0.5` and two non-events with benchmark `0.5` and model probabilities `0.4` and `0.6`, at `k = 1`, returns `1.0` or `0.0` depending on non-event order.
- Christoffersen boundary: `[1 1 1 1]` throws `Divide by zero`.
- Normal limits: `phi` at either infinity and `phi-inv` at zero or one return NaN.
