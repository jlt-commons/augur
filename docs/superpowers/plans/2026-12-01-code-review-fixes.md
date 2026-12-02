# Augur Code-Review Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every confirmed review finding and enforce EDN-native dynamic state and bounded standalone calibration, with regression tests for all original counterexamples.

**Architecture:** Keep the existing namespace boundaries and numerical APIs except for the two approved breaking contract changes. Centralize dynamic period-row classification before policy dispatch, keep public dynamic state as EDN vectors with arrays confined to numerical operations, and require explicit calibration key bounds that fail on overflow.

**Tech Stack:** Jolt/Clojure, `clojure.test`, primitive arrays only inside numerical computations, no external dependencies.

**Spec:** `docs/superpowers/specs/2026-12-01-code-review-fixes-design.md`

## Global Constraints

- Plain Jolt and the existing project toolchain only; no dependencies, IO, clocks, atoms, logging, or ambient randomness.
- Public persisted state is EDN, never primitive arrays or tagged objects.
- Deterministic behavior for identical state, inputs, and seed.
- Do not invent tuning values in `defaults`; callers supply behavioral numbers.
- Breaking changes are approved for dynamic online state representation and standalone calibration options.
- Preserve valid numerical behavior; changes must target the confirmed defects.
- Every task adds its regression tests before implementation and ends with a commit.

## Review Focus

- Sharp beta shapes at either endpoint: `prob-greater` must remain finite, ordered, and complementary (Task 7).
- Permutations of tied forecasts and tied nearest neighbors: results must not depend on input order (Task 1).
- Every combination of `:evidence`/`:learn` flags and averaging rule: member learning and weight learning must follow one contract (Task 4).
- Exact zero likelihoods and zero SQUAREM normalizations: pool weights must remain a valid simplex or fail explicitly (Task 2).
- Persisted online state and maximum-size calibration tables: round-trips and cap boundaries must be explicit, never tagged objects or silent overflow (Tasks 5 and 6).

---

### Task 1: Tie-safe calibration and forecast scoring

**Files:**
- Modify: `src/augur/calibrate.clj:102-118`
- Modify: `src/augur/score.clj:70-81,440-453`
- Test: `test/augur/calibrate_test.clj`
- Test: `test/augur/score_test.clj`

**Interfaces:**
- Consumes: Existing `cal/isotonic`, `score/auc` conventions and row shapes.
- Produces: `cal/isotonic-map [ps ys] -> (fn [p])`, `score/avg-precision [scores labels] -> number-or-nil`, and `score/matched-concordance [rows k] -> number-or-nil`, all permutation-invariant for tied inputs.

- [ ] **Step 1: Write failing tie-permutation tests**

Add `isotonic-recalibration-pools-identical-forecasts`, `average-precision-handles-ties-as-one-threshold`, and `matched-concordance-shares-tied-cutoff-candidates`. Pin at least:

```clojure
(let [f (cal/isotonic-map [0.5 0.5] [false true])
      g (cal/isotonic-map [0.5 0.5] [true false])]
  (is (= 0.5 (f 0.5) (g 0.5))))

(is (= 0.5 (score/avg-precision [0.5 0.5] [true false])
           (score/avg-precision [0.5 0.5] [false true])))

;; The Task 1 design counterexample at k=1 must equal 0.5 both before
;; and after swapping the 0.4 and 0.6 non-events.
```

Also test several unique-score inputs to ensure existing AP and isotonic behavior remains intact.

- [ ] **Step 2: Run the tests to verify the new assertions fail**

Run: `jolt -A:test -M`
Expected: FAIL in the new isotonic, average-precision, and matched-concordance assertions; all unrelated assertions remain green.

- [ ] **Step 3: Implement deterministic tie handling**

In `isotonic-map`, aggregate each distinct probability before PAVA using each group's outcome mean and count as weight. In `avg-precision`, accumulate each distinct score group's recall increment and precision after the whole group. In `matched-concordance`, include all candidates tied at the cutoff or assign them equal fractional weight; do not depend on stable sort order.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`.

- [ ] **Step 5: Commit**

```bash
git add src/augur/calibrate.clj src/augur/score.clj test/augur/calibrate_test.clj test/augur/score_test.clj
git commit -m "fix: make calibration and scoring tie-safe"
```

### Task 2: Keep linear-pool weights normalized at likelihood boundaries

**Files:**
- Modify: `src/augur/pool.clj:25-37,62-95`
- Test: `test/augur/pool_test.clj`

**Interfaces:**
- Consumes: Existing per-row probabilities, outcomes, and positive row weights.
- Produces: `pool-weights` and `pool-weights-ml`, returning finite nonnegative double arrays whose values sum to one for valid model counts, or throwing informative `ExceptionInfo` when no meaningful result exists.

- [ ] **Step 1: Write failing exact-probability tests**

Add coverage for both weight functions over:

```clojure
[[0.0]] [true] [1.0]                 ; original all-zero-likelihood case
[[0.0 0.5] [0.25 0.75]] [true false] [1.0 1.0]
[[1.0]] [true] [1.0]                 ; ordinary boundary success
```

Assert finite, nonnegative weights and a sum within `1e-12` of one. Keep existing ordinary EM/SQUAREM assertions unchanged.

- [ ] **Step 2: Run the tests to verify the zero-likelihood cases fail**

Run: `jolt -A:test -M`
Expected: FAIL because the original case returns `[0.0]` or a later SQUAREM value becomes non-finite.

- [ ] **Step 3: Normalize EM and guard SQUAREM**

Make `em-step` normalize the responsibility accumulator over rows that actually contribute rather than blindly dividing by total input weight. Preserve a normalized current vector when no row contributes, or throw informative `ExceptionInfo`. Guard zero `sx`, zero totals, and non-finite extrapolation in `pool-weights-ml` before accepting a candidate.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`, including normalized boundary weights.

- [ ] **Step 5: Commit**

```bash
git add src/augur/pool.clj test/augur/pool_test.clj
git commit -m "fix: keep pool weights normalized at zero likelihood"
```

### Task 3: Compute ledger skill from paired model/benchmark sums

**Files:**
- Modify: `src/augur/ledger.clj:53-60,123-133,161-179`
- Test: `test/augur/ledger_test.clj`

**Interfaces:**
- Consumes: Existing `add-sums`, optional per-forecast `:bench`, and decayed key sums.
- Produces: Each benchmark sum additionally carries `:model-brier`, the model Brier sum over exactly that benchmark's `:n` paired resolutions. `record` returns skill only when both paired values are available.

- [ ] **Step 1: Write failing missing/changing-benchmark tests**

Use the design's two forecasts (`p=0.9`, outcomes true/false, benchmark `0.5` only on the first) and assert matched skill `0.96`, not `-2.28`. Add a newly introduced benchmark and a `:forget 0.5` case, checking each benchmark's model and benchmark scores use the same rows and decay clock. Pin the ordinary always-present benchmark result from the existing test.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `jolt -A:test -M`
Expected: FAIL in missing-benchmark and decay-pairing assertions.

- [ ] **Step 3: Add paired model Brier sums**

When resolving a forecast with benchmark `b`, update that benchmark's existing sums and add `:model-brier` using the same `forget` and the current forecast's model Brier score. Do not update either side when `b` is absent. Compute skill as `1 - model-brier/brier` from the paired entry. Legacy entries lacking `:model-brier` must yield no skill for that benchmark rather than an unmatched fallback. Verify `fold-sums` combines the new field when keys fold into `::other`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`.

- [ ] **Step 5: Commit**

```bash
git add src/augur/ledger.clj test/augur/ledger_test.clj
git commit -m "fix: pair ledger benchmark skill scores"
```

### Task 4: Correct dynamic averaging rules and evidence

**Files:**
- Modify: `src/augur/dynamic.clj:999-1040,1088-1196`
- Test: `test/augur/dynamic_test.clj:986-1032` and related averaging tests

**Interfaces:**
- Consumes: Existing `scored`, `learned`, `linear-step`, `issued-score`, `poisson-log-predictive`, and averaging option maps.
- Produces: One internal period-classification value shared by all averaging rules; public `step`, `evidence`, `weights`, `predict`, and `log-score` behavior matching the design.

- [ ] **Step 1: Write failing averaging contract tests**

Extend `a-row-without-evidence-teaches-the-models-but-not-the-weights` to stack and synthesis, and `:learn false` coverage to all rules. Add tests for:

```clojure
;; With :forget 1.0, :evidence false leaves weights unchanged for every rule.
;; Member models learn it; :learn false member models do not learn it.
;; :learn false does update synthesis weighting state.

;; Linear expected evidence before step equals stored :ev after step:
{:a -4.851327462622927 :b -5.353004201278305}

;; Fully named under-summed priors throw ExceptionInfo.
(d/averaged models {:forget 1.0 :prior {:a 0.2 :b 0.2}})

;; Equal-weight Poisson means 1 and e, outcome zero:
(is (< (Math/abs (- -1.5281633245672
                    (d/log-score avg [{:x [1.0] :y 0}]))) 1e-12))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `jolt -A:test -M`
Expected: FAIL in stack/synthesis flags, stored linear evidence, prior validation, and exact Poisson mixture assertions.

- [ ] **Step 3: Centralize row classification and fix each policy**

Compute `{:all rows :scored (scored rows) :learned (learned rows)}` once in `step-averaged` or an equivalent single helper. Stack and synthesis consume only scored rows for weight/calibration updates; member models consume all rows and apply `learned` internally. Synthesis updates for `:learn false` because it is weighting state. Route evidence-weighted linear models through `linear-step`. Reject fully specified priors whose shares do not sum to one within a small numerical tolerance. Compute averaged Poisson log score by weighted log-sum-exp of member predictive probabilities.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`, including all four averaging rules' flag contracts.

- [ ] **Step 5: Commit**

```bash
git add src/augur/dynamic.clj test/augur/dynamic_test.clj
git commit -m "fix: correct dynamic averaging evidence and weights"
```

### Task 5: Make dynamic online state EDN-native

**Files:**
- Modify: `src/augur/dynamic.clj` constructor and all array/state boundaries
- Modify: `test/augur/dynamic_test.clj`
- Modify: `README.md` state conventions if clarification is needed

**Interfaces:**
- Consumes: The corrected averaging behavior from Task 4.
- Produces: Public model state with `:m` as a vector of `k` numbers, `:c` as a flat row-major vector of `k*k` numbers, and optional `:sv` as a vector of `k` numbers; nested averaged/synthesis states follow the same schema. Numerical functions may create local arrays but cannot return them in state.

- [ ] **Step 1: Write failing EDN round-trip tests**

For logistic, Poisson, linear, pooled-layout, grouped-shrink, and averaged states, assert immediately after construction and after multiple steps:

```clojure
(is (= state (clojure.edn/read-string (pr-str state))))
```

Include synthesis and issued nested states. Migrate existing tests that call `aget`, `alength`, `aclone`, or `double-array` directly on public state to the vector representation while retaining numerical assertions.

- [ ] **Step 2: Run the tests to verify persistence fails**

Run: `jolt -A:test -M`
Expected: FAIL with tagged-object reader errors or array/vector assertion mismatches.

- [ ] **Step 3: Move arrays inside computational boundaries**

Construct public `:m`, `:c`, and `:sv` as vectors. Convert to fresh arrays in `discounted`, `linear-step`, update/scoring paths, and other numerical boundaries that mutate or require primitive access; convert results back before associating public state. Keep issued-state identity grouping and deterministic behavior intact. Do not add a parallel conversion API.

- [ ] **Step 4: Run the tests to verify EDN and numerical behavior pass**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`; every online state round-trips and Task 4 regressions remain green.

- [ ] **Step 5: Commit**

```bash
git add src/augur/dynamic.clj test/augur/dynamic_test.clj README.md
git commit -m "fix: make dynamic online state EDN-native"
```

### Task 6: Bound standalone online calibration explicitly

**Files:**
- Modify: `src/augur/calibrate.clj:15-24,84-100`
- Modify: `src/augur/ledger.clj:123-130`
- Modify: `test/augur/calibrate_test.clj`
- Modify: `test/augur/ledger_test.clj`
- Modify: `README.md` calibration conventions

**Interfaces:**
- Consumes: `cal/learn [cal outcomes {:keys [edges forget max-keys]}]`.
- Produces: Required positive integer `:max-keys`; overflow throws `ExceptionInfo` with `{:max-keys ... :keys ...}` and does not silently evict. Ledger supplies `:max-keys 1` to its internal single-key learn call.

- [ ] **Step 1: Write failing cap and migration tests**

Add tests for a missing/invalid cap, exactly-full tables, empty decay batches at the cap, and overflow by one new key. Assert overflow throws and no history is silently folded away. Update standalone calibration calls to supply a small explicit cap and keep `cal/defaults` free of an invented cap. Ledger tests must remain externally unchanged.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `jolt -A:test -M`
Expected: FAIL because standalone learn accepts missing caps and unbounded new keys.

- [ ] **Step 3: Enforce the cap before adding keys**

Validate the option on every `learn` call. Decay at most `:max-keys` existing entries, then validate all new keys in the batch before committing additions; throw on overflow. Preserve the existing pure value-update API and key pass-through in `calibrate`. Supply `:max-keys 1` internally from the ledger and document migration for standalone callers.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`, including bounded empty batches and unchanged ledger behavior.

- [ ] **Step 5: Commit**

```bash
git add src/augur/calibrate.clj src/augur/ledger.clj test/augur/calibrate_test.clj test/augur/ledger_test.clj README.md
git commit -m "fix: bound standalone calibration keyspace"
```

### Task 7: Make concentrated beta comparisons accurate

**Files:**
- Modify: `src/augur/beta.clj:98-111`
- Modify if needed for shared stable numerics: `src/augur/special.clj`
- Test: `test/augur/beta_test.clj`

**Interfaces:**
- Consumes: Existing beta posterior maps and stable special functions.
- Produces: `beta/prob-greater [post-a post-b] -> double` with accurate tail behavior and no fixed-quadrature dependency.

- [ ] **Step 1: Write failing extreme-shape and invariant tests**

Pin the original `Beta(1e6,1)` versus `Beta(1,1e6)` case, expecting `P(A>B)` within `1e-12` of one and `P(B>A)` within `1e-12` of zero. Add sharp lower-tail, moderate-shape, and symmetry cases:

```clojure
(is (< (Math/abs (- 1.0 (+ (beta/prob-greater a b)
                           (beta/prob-greater b a)))) 1e-10))
```

Use existing scipy/reference cases as ordinary-value controls and assert every result is finite and in `[0,1]`.

- [ ] **Step 2: Run the tests to verify the fixed quadrature fails**

Run: `jolt -A:test -M`
Expected: FAIL on concentrated-tail and complementarity assertions.

- [ ] **Step 3: Implement stable beta comparison**

Replace the delayed fixed Gauss-Legendre rule with a dependency-free tail-aware/adaptive or specialized algorithm using log-density scaling. The algorithm must avoid overflow/underflow and converge without simply increasing the old node count. Document its stopping rule and any genuinely unrepresentable limiting cases.

- [ ] **Step 4: Run the tests to verify accuracy and invariants**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`, including extreme and ordinary reference values.

- [ ] **Step 5: Commit**

```bash
git add src/augur/beta.clj src/augur/special.clj test/augur/beta_test.clj
git commit -m "fix: compare concentrated beta posteriors accurately"
```

### Task 8: Handle degenerate statistical boundaries and verify the branch

**Files:**
- Modify: `src/augur/ftest.clj:173-185`
- Modify: `src/augur/special.clj:64-84`
- Modify: `test/augur/ftest_test.clj`
- Modify: `test/augur/special_test.clj`
- Modify: `README.md` only if final migration notes remain undocumented

**Interfaces:**
- Consumes: Existing Christoffersen transition counts and normal special functions.
- Produces: Degenerate Christoffersen results without division by zero and standard normal limits at infinities and probability endpoints.

- [ ] **Step 1: Write failing boundary tests**

Add all-zero, all-one, empty, and constant Christoffersen sequences, asserting finite statistics and probabilities in `[0,1]` without exceptions. Add:

```clojure
(is (= 0.0 (sp/phi Double/NEGATIVE_INFINITY)))
(is (= 1.0 (sp/phi Double/POSITIVE_INFINITY)))
(is (= Double/NEGATIVE_INFINITY (sp/phi-inv 0.0)))
(is (= Double/POSITIVE_INFINITY (sp/phi-inv 1.0)))
```

Keep existing interior reference-value assertions unchanged.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `jolt -A:test -M`
Expected: FAIL with division by zero or NaN endpoint results.

- [ ] **Step 3: Implement guards and endpoint cases**

Guard both Christoffersen transition denominators and the overall transition-count denominator while preserving the likelihood-ratio expression's `xlogy` behavior. Return standard normal limits explicitly before incomplete-gamma and Halley calculations. Finish any remaining README migration notes for dynamic vectors and required calibration caps.

- [ ] **Step 4: Run the full suite and original-counterexample verification**

Run: `jolt -A:test -M`
Expected: `0 failures, 0 errors`.

Then evaluate every example in the design appendix against the final files. Expected: all return the corrected values or documented exceptions, all dynamic states round-trip through EDN, and calibration never exceeds its supplied cap. Run Jolt diagnostics for changed files and address new errors.

- [ ] **Step 5: Inspect and commit the final task**

Run `git diff --check`, `git status --short`, and inspect the complete diff. Expected: no whitespace errors, temporary instrumentation, build output, or unrelated changes.

```bash
git add src/augur/ftest.clj src/augur/special.clj test/augur/ftest_test.clj test/augur/special_test.clj README.md
git commit -m "fix: handle degenerate statistical boundaries"
```

## Final Handoff

After Task 8, request an independent whole-branch review. Apply and test any legitimate follow-up fixes, rerun `jolt -A:test -M`, and ensure the working tree is clean before pushing `fix/code-review-findings` and opening the PR.
