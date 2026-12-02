(ns augur.special-test
  "Expected values from scipy (betainc, betaincinv, chi2.sf, t.cdf, norm)."
  (:require [augur.special :as sp]
            [clojure.test :refer [deftest is testing]]))

(defn- close? [a b tol] (< (Math/abs (- (double a) (double b))) tol))

(deftest distributions
  (is (close? 0.07363827012030295 (sp/chi2-sf 3.2 1) 1e-12))
  (is (close? 0.2018965179946554 (sp/chi2-sf 3.2 2) 1e-12))
  (is (close? 0.057558451972636406 (sp/chi2-sf 7.5 3) 1e-12))
  (is (close? 0.1251503170853385 (sp/t-cdf -1.3 5.0) 1e-12))
  (is (close? 0.9432370873896009 (sp/t-cdf 2.1 3.5) 1e-12)))

(deftest the-normal-to-double-precision
  (is (close? 0.5 (sp/phi 0.0) 1e-16))
  (is (close? 0.9750021048517795 (sp/phi 1.96) 1e-15))
  (is (close? 2.8665157187919344e-07 (sp/phi-sf 5.0) 1e-18) "no cancellation in the upper tail")
  (doseq [p [1e-10 0.001 0.3 0.5 0.975 0.999999]]
    (is (close? p (sp/phi (sp/phi-inv p)) (* 1e-13 (max p 1e-3))) p)))

(deftest normal-limits
  ;; the cdf at the infinities and the quantile at its open endpoints are
  ;; the standard normal's own limits, not a NaN out of an incomplete gamma
  ;; or a Halley step fed an infinite argument
  (is (= 0.0 (sp/phi Double/NEGATIVE_INFINITY)))
  (is (= 1.0 (sp/phi Double/POSITIVE_INFINITY)))
  (is (= 1.0 (sp/phi-sf Double/NEGATIVE_INFINITY)))
  (is (= 0.0 (sp/phi-sf Double/POSITIVE_INFINITY)))
  (is (= Double/NEGATIVE_INFINITY (sp/phi-inv 0.0)))
  (is (= Double/POSITIVE_INFINITY (sp/phi-inv 1.0)))
  (testing "a NaN and a probability outside [0, 1] stay undefined"
    (is (Double/isNaN (double (sp/phi Double/NaN))))
    (is (Double/isNaN (double (sp/phi-inv -0.1))))
    (is (Double/isNaN (double (sp/phi-inv 1.1))))))

(deftest the-regularized-incomplete-beta
  (is (close? 0.5248 (sp/beta-inc 2 3 0.4) 1e-12) "a closed form: I_0.4(2,3)")
  (is (close? 0.5 (sp/beta-inc 0.5 0.5 0.5) 1e-12) "symmetric at the middle")
  (is (close? 0.4 (sp/beta-inc 1 1 0.4) 1e-12) "Beta(1,1) is uniform")
  (is (close? 0.10591207961185312 (sp/beta-inc 20.5 0.5 0.9375) 1e-9)
      "a half-integer with mass piled at 1")
  (is (= 0.0 (sp/beta-inc 2 3 0.0)))
  (is (= 1.0 (sp/beta-inc 2 3 1.0))))

(deftest the-inverse-recovers-the-quantile
  (is (close? 0.17673609713125732 (sp/beta-inc-inv 2.5 1.5 0.025) 1e-9))
  (is (close? 0.9612523822148348 (sp/beta-inc-inv 2.5 1.5 0.975) 1e-9))
  (is (close? 0.4 (sp/beta-inc-inv 2 3 0.5248) 1e-9)))

(deftest gauss-legendre-integrates-polynomials-exactly
  (let [[xs ws] (sp/gauss-legendre 5)
        int (fn [f] (reduce + (map #(* %2 (f %1)) xs ws)))]
    (is (close? 2.0 (int (constantly 1.0)) 1e-14))
    (is (close? (/ 2.0 3.0) (int #(* % %)) 1e-14))
    (is (close? (/ 2.0 9.0) (int #(Math/pow % 8)) 1e-14) "degree 2n - 1 = 9 and below")))

;; --- whole-branch review regressions: small shapes, deep tails, NaN -------------------------------

(deftest the-logit-density-is-finite-for-small-shapes-everywhere
  ;; Beta(a, 1)'s logit density is a ln σ(w) + ln σ(-w) + a w - ln a, all of
  ;; it finite; the D in its form used to read log 0 at -800 against a mode
  ;; near -4, an infinite density and NaN comparisons. Pinned against the
  ;; closed form: for b = 1, ln g(w) = a ln σ(w) + ln σ(-w) = (a + 1) ln σ(w) - w
  ;; (since ln σ(-w) = ln σ(w) - w), so the drop below the mode is
  ;; (a + 1)(ln σ(w) - ln σ(w*)) - (w - w*), each ln σ by its stable branch.
  (doseq [[a b w] [[0.01 1.0 -4004.6] [0.01 1.0 -2000.0] [0.02 1.0 -800.0] [0.001 1.0 -8000.0]
                   [1.0 0.02 800.0] [3.0 7.0 -60.0] [3.0 7.0 60.0] [1e6 1.0 13.8] [0.5 0.5 0.0]]]
    (let [g (sp/beta-logit-log-density a b w)
          mode (sp/beta-logit-mode a b)]
      (is (Double/isFinite (double g)) [a b w g "finite"])
      (when (= b 1.0)
        (let [ln-sigma (fn [t] (if (neg? t) (- t (Math/log1p (Math/exp t))) (- (Math/log1p (Math/exp (- t))))))
              want (- (* (+ a 1.0) (- (ln-sigma w) (ln-sigma mode))) (- w mode))
              got (- g (sp/beta-logit-log-density a b mode))]
          (is (Double/isFinite (double want)) [a w want "the reference is finite"])
          (is (<= (Math/abs (- got want)) (+ 1e-12 (* 1e-12 (Math/abs want))))
              [a w g want got "Beta(a, 1): the drop below the mode is (a + 1)(ln σ(w) - ln σ(w*)) - (w - w*)"]))))))

(deftest normal-tail-and-quantile-propagate-nan
  ;; deferred from Task 8: the NaN cases `phi` already pins, for its tail and
  ;; inverse
  (is (Double/isNaN (double (sp/phi-sf Double/NaN))))
  (is (Double/isNaN (double (sp/phi-inv Double/NaN))))
  (is (= 0.0 (sp/phi-sf Double/POSITIVE_INFINITY)))
  (is (= 1.0 (sp/phi-sf Double/NEGATIVE_INFINITY)))
  (is (= Double/POSITIVE_INFINITY (sp/phi-inv 1.0)))
  (is (= Double/NEGATIVE_INFINITY (sp/phi-inv 0.0)))
  (is (Double/isNaN (double (sp/phi-inv -0.1))))
  (is (Double/isNaN (double (sp/phi-inv 1.1)))))

;; --- PR #2 review regressions ---------------------------------------------------------------------

(deftest the-logit-range-is-as-wide-as-the-density-not-its-small-shape
  ;; Beta(1000, 0.001)'s curvature at the mode gives a scale of sqrt(1/a + 1/b)
  ;; = 31.6, set by the small shape, but below the mode the density falls
  ;; through e^-40 within a few units: a range 1250 wide there put every node
  ;; of the first rule where the density underflows, and the table kept the
  ;; whole lower half as one leaf of mass 0. Each end must sit where the log
  ;; density has fallen by about 40 (the e^-40 the range promises), no further.
  (doseq [[a b] [[1000.0 0.001] [0.001 1000.0] [1e6 0.001] [15.0 7.0] [0.5 1e5] [1.0 1.0]]]
    (let [[lo hi] (sp/beta-logit-range a b)
          mode (sp/beta-logit-mode a b)
          peak (sp/beta-logit-log-density a b mode)
          fall #(- peak (sp/beta-logit-log-density a b %))]
      (is (< lo mode hi) [a b lo hi])
      (is (<= 39.0 (fall lo) 41.0) [a b :lo lo (fall lo)])
      (is (<= 39.0 (fall hi) 41.0) [a b :hi hi (fall hi)]))))

(defn- brute-cdf
  "Beta(a, b)'s cdf at logit w by brute force, independent of the library's
  density and integrator: its logit density written directly, exp(a ln σ(t)
  + b ln σ(-t)) (accurate here, where a ln σ(t) is O(1) and b is small), the
  normalizing constant left out as it cancels, and 20-point Gauss-Legendre
  on 400 equal panels over each of [0, w], [w, 40], [40, 1e3], [1e3, 1e4],
  [1e4, 1e5]. Below 0 these shapes have no mass a double sees, and beyond
  1e5 the slow tail is e^-100 of it."
  [a b w]
  (let [ls (fn [t] (- (min t 0.0) (Math/log1p (Math/exp (- (Math/abs t))))))
        g (fn [t] (Math/exp (+ (* a (ls t)) (* b (ls (- t))))))
        [xs ws] (sp/gauss-legendre 20)
        integ (fn [lo hi]
                (let [h (/ (- hi lo) 400.0)]
                  (reduce + (for [i (range 400) [x wt] (map vector xs ws)
                                  :let [c (+ lo (* (+ i 0.5) h))]]
                              (* 0.5 h wt (g (+ c (* 0.5 h x))))))))
        below (integ 0.0 w)]
    (/ below (+ below (integ w 40.0) (integ 40.0 1e3) (integ 1e3 1e4) (integ 1e4 1e5)))))

(deftest the-cdf-table-keeps-the-mass-below-a-small-shape-mode
  ;; The table's cdf of Beta(1e6, 0.001) at w = 21.72 read 0.00146 for
  ;; 0.0073017: the lower half of the table had been dropped. The table is
  ;; read over the central range, where the density is within e^-15 of its
  ;; peak (`augur.beta/prob-greater` takes the incomplete beta beyond), so
  ;; each point there is checked against a brute-force integral, both arms.
  ;; The table agrees with it to about 1e-11 relative (the incomplete beta,
  ;; whose ln B at a + b = 1e6 is good to about 1e-10, only to 1.2e-7).
  (doseq [[a b ws] [[1e6 0.001 [15.0 18.0 21.72 25.0 100.0]]
                    [1000.0 0.001 [5.0 8.0 13.8 20.0 200.0]]]]
    (let [tbl (sp/beta-logit-cdf a b)
          mirror (sp/beta-logit-cdf b a)
          [clo chi] (sp/beta-logit-central-range a b 15.0)]
      (doseq [w ws]
        (let [want (brute-cdf a b w)]
          (is (<= clo w chi) [a b w "inside the central range"])
          (is (< (Math/abs (- (sp/beta-logit-cdf-at tbl w) want)) (* 1e-9 want))
              [a b w want (sp/beta-logit-cdf-at tbl w)])
          (is (< (Math/abs (- (- 1.0 (sp/beta-logit-cdf-at mirror (- w))) want)) (max 1e-15 (* 1e-9 want)))
              [b a (- w) "the mirror image"]))))))

(deftest cdf-tables-stay-small
  ;; Beta(0.001, 1000), the mirror of a 12-leaf table, spent the whole
  ;; 20000-leaf budget on the rounding of a log density whose two large
  ;; terms cancel (written with the larger shape first they share a sign),
  ;; and Beta(0.5, 1e5) took 3172 leaves. A table is built per call, so its
  ;; size is its cost.
  (doseq [[a b] [[0.001 1000.0] [1000.0 0.001] [0.5 1e5] [1e5 0.5] [3.5 99997.5] [100.0 0.001] [1e6 1e6]]]
    (is (< (count (:leaves (sp/beta-logit-cdf a b))) 200) [a b (count (:leaves (sp/beta-logit-cdf a b)))])))

(deftest the-continued-fractions-converge-for-large-shapes
  ;; The fractions and the series stopped after 1000 terms and returned what
  ;; they had: I_1/2(1e8, 1e8), exactly 1/2 by symmetry, read 0.50013, and
  ;; P(1e8, 1e8), 1/2 + 1/(3 sqrt(2 pi a)) to O(1/a), read 0.0399. The front
  ;; factor exp(-ln B(a, b) + ...) carries the rounding of log-gammas near
  ;; 3.6e9, whose ulp is 5e-7, so at these shapes the value is good to about
  ;; 1e-6, not to the last digit (measured: 1.2e-7 and 1.3e-7 off).
  (is (close? 0.5 (sp/beta-inc-at-logit 1e8 1e8 0.0) 1e-6))
  (is (close? 0.5 (sp/beta-inc 1e8 1e8 0.5) 1e-6))
  (is (close? 1.0 (+ (sp/beta-inc-at-logit 1e8 1e8 0.0) (sp/beta-sf-at-logit 1e8 1e8 0.0)) 2e-6))
  (is (close? (+ 0.5 (/ 1.0 (* 3.0 (Math/sqrt (* 2.0 Math/PI 1e8))))) (sp/gamma-p 1e8 1e8) 1e-6))
  (is (close? 1.0 (+ (sp/gamma-p 1e8 1e8) (sp/gamma-q 1e8 1e8)) 1e-12))
  ;; just above a + 1 Q is the continued fraction's: P(a, a + 1) is P(a, a)
  ;; plus about one unit of the density at its peak, 1 / sqrt(2 pi a)
  (is (close? (+ 0.5 (/ 1.0 (* 3.0 (Math/sqrt (* 2.0 Math/PI 1e8)))) (/ 1.0 (Math/sqrt (* 2.0 Math/PI 1e8))))
              (- 1.0 (sp/gamma-q 1e8 (+ 1e8 1.0))) 1e-6)
      "the continued-fraction side, just above a + 1")
  (testing "a fraction that cannot converge says so instead of returning a partial value"
    (is (thrown-with-msg? Exception #"did not converge" (sp/beta-inc 1e30 1e30 0.5)))
    (is (thrown-with-msg? Exception #"did not converge" (sp/gamma-p 1e30 1e30)))))
