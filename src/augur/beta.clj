(ns augur.beta
  "Beta posteriors on a probability, learned from outcomes, with old
  evidence fading back toward the prior.

  A posterior is a map {:kind :beta :a :b :a0 :b0}: the current parameters
  and the prior's, plain EDN. Its evidence is a + b - a0 - b0, the number of
  observations it holds after forgetting. Forgetting is by step count, so a
  posterior idle for five steps decays by f^5 when it is next read, with no
  write in between.

  Where a function takes a posterior, nil stands for the prior given as
  `:prior` in its options."
  (:require [augur.math :as m]
            [augur.special :as sp]))

(defn prior
  "The prior Beta(a, b)."
  [a b]
  (let [a (double a) b (double b)]
    (when-not (and (pos? a) (pos? b))
      (throw (ex-info "augur.beta/prior needs a > 0 and b > 0" {:a a :b b})))
    {:kind :beta :a a :b b :a0 a :b0 b}))

(defn jeffreys
  "Jeffreys' prior Beta(1/2, 1/2): it keeps the upper end of 0 in n open and
  the lower end of n in n, which a flat prior understates."
  []
  (prior 0.5 0.5))

(defn- post-or-prior [post opts]
  (or post (:prior opts)
      (throw (ex-info "augur.beta: a nil posterior needs :prior" {}))))

(defn from-counts
  "The posterior after k successes in n trials under `prior`."
  [k n prior]
  (when-not (<= 0 k n)
    (throw (ex-info "augur.beta/from-counts needs 0 <= k <= n" {:k k :n n})))
  (-> prior (update :a + k) (update :b + (- n k))))

(defn decay
  "The posterior after `steps` steps of forgetting at rate f (f^steps of
  its evidence kept): a' = a0 + f^steps (a - a0), and likewise b."
  [post f steps]
  (let [{:keys [a b a0 b0]} post
        k (Math/pow (double f) (double steps))]
    (assoc post :a (+ a0 (* k (- a a0))) :b (+ b0 (* k (- b b0))))))

(defn observe
  "The posterior after one outcome: true or false, or a number in [0 1]
  for a partial success. Options: :forget f decays the evidence by one step
  first (1, none, when absent); :weight w counts the outcome w times (1);
  :prior stands in for a nil posterior."
  [post outcome {:keys [forget weight] :or {forget 1.0 weight 1.0} :as opts}]
  (let [post (cond-> (post-or-prior post opts) (< forget 1.0) (decay forget 1))
        y (cond (true? outcome) 1.0 (false? outcome) 0.0 :else (double outcome))
        w (double weight)]
    (when-not (<= 0.0 y 1.0)
      (throw (ex-info "augur.beta/observe needs an outcome in [0 1]" {:outcome outcome})))
    (-> post (update :a + (* w y)) (update :b + (* w (- 1.0 y))))))

(defn mean
  "The posterior mean a / (a + b)."
  ^double [{:keys [a b]}]
  (/ a (+ a b)))

(defn evidence
  "The observations the posterior holds beyond its prior: a + b - a0 - b0."
  ^double [{:keys [a b a0 b0]}]
  (- (+ a b) a0 b0))

(defn cdf
  "P(p <= x)."
  ^double [{:keys [a b]} x]
  (sp/beta-inc a b x))

(defn quantile
  "The q-quantile of the posterior."
  ^double [{:keys [a b]} q]
  (sp/beta-inc-inv a b q))

(defn interval
  "The central credible interval at `level`: [lo hi]."
  [post level]
  (let [t (/ (- 1.0 level) 2.0)]
    [(quantile post t) (quantile post (- 1.0 t))]))

(defn prob-above
  "P(p > x)."
  ^double [post x]
  (- 1.0 (cdf post x)))

(defn prob-between
  "P(lo < p < hi)."
  ^double [post lo hi]
  (- (cdf post hi) (cdf post lo)))

(def ^:private central-drop
  "How far below its peak Beta(a, b)'s logit-space density may have fallen
  for its cdf still to be read from `augur.special/beta-logit-cdf`: the
  table's relative error is a few 1e-14 up to a fall of 10 and 2e-11 at 15
  (measured against closed forms over seven shapes), while
  `augur.special/beta-inc-at-logit`'s is (a + b) . 3e-15 through the body,
  1.6e-9 at a + b = 1e6, and a few 1e-14 in a deep tail, read at the logit
  so that it stays relative where expit(w) has underflowed. Beyond it the
  table's error grows like e^drop, so there `beta-inc-at-logit` is the
  better of the two, and the switch costs no more than
  the table's floor: the two agree at the edge to within `beta-logit-noise`
  of B, absolute, where G_B is already small."
  15.0)

(defn prob-greater
  "P(p_A > p_B) for independent posteriors: the integral of A's density times
  B's cdf, in logit space, where the beta density is log-concave for every
  shape and a concentrated one stays representable. B's cdf is read two
  ways: over B's central range (`augur.special/beta-logit-central-range`,
  where its density is within `central-drop` of its peak) from the
  normalized cumulative table `augur.special/beta-logit-cdf`, built on
  first use and exact to a few 1e-14 relative there, which a near-balanced
  pair needs (Beta(1e6, 1) against Beta(999999, 1) is a / (a + c) exactly,
  and the incomplete beta at c = 1e6 moves it by 6e-10); beyond that range
  from the regularized incomplete beta read at the logit,
  `augur.special/beta-inc-at-logit` (x = σ(w) with its front factor and
  fraction taken from ln x, never from x), which keeps a deep tail's
  relative accuracy where the table's leaves are under its floor and
  where expit(w) has underflowed to 0 (a Beta(5, 1) cdf of 1.4e-87 at
  -40 agrees with x^5 to 3e-14; a Beta(0.02, 1) cdf at -800 is
  1.1253517471925908e-7, e^-16 to the last digit, where expit(-800) is
  0). A's density is integrated against it by adaptive bisection over the
  range holding all but e^-40 of A, split at A's mode
  (`augur.special/adaptive-integral`: a 10-point Gauss-Legendre rule, a
  panel kept once its halves agree with it to within max(`beta-logit-noise`
  of A times its half's mass, that noise read at the panel's mid times the
  panel's mass), when rounding-limited, after 50 cuts, when its mass is
  sub-normal, or at 20000 leaves per half), and the result is divided by
  A's mass over the same range, which cancels any error in ln B(a, b).

  Returns a finite double in [0, 1]. Arms too far apart for their ranges to
  touch give exactly 0 or 1; the same posterior against itself gives exactly
  1/2 (the integral of g G is G^2 / 2). P(B > A) is `prob-greater` with the
  arms swapped: it equals 1 - P(A > B) to the integrators' tolerance, not by
  construction."
  ^double [post-a post-b]
  (let [{aa :a ba :b} post-a {ab :a bb :b} post-b]
    (if (and (= aa ab) (= ba bb))
      ;; the integral of a density against its own cdf is exactly 1/2
      ;; (d G^2 / 2), whatever the shape; quadrature would only round it
      0.5
      (let [g-a (fn [^double w] (Math/exp (sp/beta-logit-log-density aa ba w)))
            [lo hi] (sp/beta-logit-range aa ba)
            mode (sp/beta-logit-mode aa ba)
            noise (sp/beta-logit-noise aa ba)
            mass-a (sp/adaptive-integral g-a lo hi noise mode)]
        (if (zero? mass-a)
          0.0
          (let [table-b (sp/beta-logit-cdf ab bb)
                [clo chi] (sp/beta-logit-central-range ab bb central-drop)
                cdf-b (fn [^double w]
                        (if (<= clo w chi)
                          (sp/beta-logit-cdf-at @table-b w)
                          (sp/beta-inc-at-logit ab bb w)))]
            (m/clamp 0.0 1.0
                     (/ (sp/adaptive-integral
                        (fn [^double w] (* (g-a w) (cdf-b w)))
                        lo hi noise mode)
                        mass-a))))))))

(defn sample
  "[p rng']: a draw from the posterior, for Thompson sampling, from the
  generator state `rng` (`augur.math/rng-state`), and the state after it."
  [rng {:keys [a b]}]
  (m/with-rng rng #(m/beta! % a b)))

(defn explain
  "What a person or a prompt reads: {:mean :interval :evidence} at `level`."
  [post level]
  {:mean (mean post) :interval (interval post level) :evidence (evidence post)})

;; --- pass@k and pass^k ----------------------------------------------------------------------

(defn pass-at-k
  "The unbiased pass@k from n runs with c passes: the chance at least one of
  k draws without replacement passes, 1 - C(n-c, k) / C(n, k), as a
  running product so the binomials never overflow. 0 with no runs or k 0."
  ^double [n c k]
  (cond
    (or (zero? n) (zero? k)) 0.0
    (< (- n c) k) 1.0
    :else (- 1.0 (reduce * 1.0 (map #(- 1.0 (/ (double k) %)) (range (inc (- n c)) (inc n)))))))

(defn pass-power-k
  "pass^k: the chance k independent runs all pass, (c/n)^k. Biased on
  purpose: the unbiased C(c, k) / C(n, k) is zero whenever c < k, which
  tells hard cases apart not at all. 0 with no runs."
  ^double [n c k]
  (if (zero? n) 0.0 (Math/pow (/ (double c) n) k)))
