(ns augur.beta-test
  "Reference values are scipy's (betainc, betaincinv, 200-point
  Gauss-Legendre for P(A > B)), as samizdat's stats tests pin them."
  (:require [augur.beta :as beta]
            [augur.math :as m]
            [augur.special :as sp]
            [clojure.edn]
            [clojure.test :refer [deftest is testing]]))

(defn- close? [expected actual tol]
  (and (number? actual) (< (Math/abs (- (double expected) (double actual))) tol)))

(defn- post [k n] (beta/from-counts k n (beta/jeffreys)))

(defn- rel-close?
  "Relative agreement: |got - want| <= rtol . |want|. Unlike an absolute
  tolerance this cannot be met by 0 for a tiny positive `want`."
  [rtol want got]
  (and (number? got) (Double/isFinite (double got)) (pos? want)
       (<= (Math/abs (/ (- (double got) (double want)) (double want))) rtol)))

(deftest a-credible-interval-is-honest-at-small-n
  (let [[lo hi] (beta/interval (post 2 3) 0.95)]
    (is (close? 0.1767 lo 1e-3))
    (is (close? 0.9613 hi 1e-3)))
  (let [[lo hi] (beta/interval (post 14 20) 0.95)]
    (is (close? 0.4828 lo 1e-3))
    (is (close? 0.8639 hi 1e-3)))
  (testing "zero successes is not zero: Jeffreys' prior keeps the upper end open"
    (let [[lo hi] (beta/interval (post 0 3) 0.95)]
      (is (< lo 0.001))
      (is (close? 0.5356 hi 1e-3)))))

(deftest the-chance-a-rate-lies-in-a-zone
  (is (close? 0.1059 (beta/prob-between (post 20 20) 0.0625 0.9375) 1e-3))
  (is (close? 0.1059 (beta/prob-between (post 0 20) 0.0625 0.9375) 1e-3))
  (is (close? 0.9996 (beta/prob-between (post 14 20) 0.0625 0.9375) 1e-3))
  (is (close? 0.9480 (beta/prob-between (post 2 3) 0.0625 0.9375) 1e-3))
  (is (close? (- 1.0 (beta/cdf (post 2 3) 0.4)) (beta/prob-above (post 2 3) 0.4) 1e-15)))

(deftest pass-at-k-and-pass-power-k
  (is (close? 0.7 (beta/pass-at-k 20 14 1) 1e-12))
  (is (close? (- 1.0 (/ 6.0 15504.0)) (beta/pass-at-k 20 14 5) 1e-12) "1 - C(6,5)/C(20,5)")
  (is (= 1.0 (beta/pass-at-k 20 19 5)) "fewer failures than k: certain")
  (is (= 0.0 (beta/pass-at-k 20 0 5)))
  (is (close? (Math/pow 0.7 5) (beta/pass-power-k 20 14 5) 1e-12))
  (is (= 0.0 (beta/pass-power-k 0 0 3)) "no runs is no reliability, not an error"))

(deftest the-probability-one-arm-beats-another
  (is (close? 0.9724 (beta/prob-greater (post 14 20) (post 8 20)) 2e-3))
  (is (close? 0.5 (beta/prob-greater (post 10 20) (post 10 20)) 1e-6) "the same record is a coin flip")
  (is (< (beta/prob-greater (post 8 20) (post 14 20)) 0.03)))

;; The comparisons below pin what the fixed 200-point rule could not: a density
;; concentrated within 1e-6 of an end, two such densities, and a singular one.
;; Every expected value is derived here, not sampled from the implementation.

(defn- factorial [n] (reduce *' 1N (range 1 (inc n))))

(defn- exact-greater
 "P(A > B) in exact rationals for integer Beta(a, b) against integer
 Beta(c, d): B's cdf is the binomial sum Σ_{j=c}^{c+d-1} C(c+d-1, j) x^j
 (1-x)^(c+d-1-j), and each of its terms integrates against A's density to
 B(a+j, b+c+d-1-j) / B(a, b)."
 [a b c d]
 (let [n (dec (+ c d))
       choose (fn [j] (/ (factorial n) (*' (factorial j) (factorial (- n j)))))
       B (fn [p q] (/ (*' (factorial (dec p)) (factorial (dec q))) (factorial (dec (+ p q)))))]
   (double (reduce + (for [j (range c (inc n))]
                       (*' (choose j) (/ (B (+ a j) (+ b (- n j))) (B a b))))))))

(defn- beta-c1-cdf
 "Beta(c, 1)'s cdf at logit w, exp(c ln sigma(w)), with ln sigma from the
 softplus so its error is a few 1e-16 relative at any c (x^c through
 Math/pow and expit loses c . 1e-16, 2e-10 at c = 1e6)."
 [c w]
 (Math/exp (* c (if (pos? w) (- (Math/log1p (Math/exp (- w))))
                  (- w (Math/log1p (Math/exp w)))))))

(defn- central-edge
  "The lower edge of the cdf table's central range for Beta(c, 1): the logit
  at which its density has fallen by 15 from its peak, where `prob-greater`
  switches from the table to `beta-inc`."
  [c]
  (first (sp/beta-logit-central-range c 1.0 15.0)))

(deftest concentrated-arms-compare-accurately
 (let [a (beta/prior 1e6 1) b (beta/prior 1 1e6)]
   (is (close? 1.0 (beta/prob-greater a b) 1e-12) "P(A > B) is one to 1e-12")
   (is (close? 0.0 (beta/prob-greater b a) 1e-12) "P(B > A) is zero to 1e-12"))
 ;; Beta(n, 1) against Beta(1, n): P(B > A) is the integral of n (1-x)^(n-1)
 ;; against A's cdf x^n, which is n B(n+1, n) = n n! (n-1)! / (2n)!.
 (doseq [n [2 3 5 10 100]]
   (let [a (beta/prior n 1) b (beta/prior 1 n)
         p (Math/exp (+ (Math/log n) (m/log-gamma (inc n)) (m/log-gamma n)
                        (- (m/log-gamma (inc (* 2 n))))))]
     (is (close? (- 1.0 p) (beta/prob-greater a b) 1e-12) [n :a-over-b])
     (is (close? p (beta/prob-greater b a) 1e-12) [n :b-over-a]))))

(deftest near-balanced-arms-are-exact-to-the-last-digit
  ;; Beta(a, 1) against Beta(c, 1): P(A > B) = E[B^a] = ∫ a x^(a-1) x^c dx = a / (a + c),
  ;; exactly, so a near-balanced concentrated pair has its answer to a double's
  ;; rounding: a = 1e6 against c = 999999 is 0.500000250000125. Each direction is
  ;; pinned by the closed form rather than by 1 - p, so neither can borrow the
  ;; other's error; an evaluation of B's cdf good to c . 1e-15 relative, which is
  ;; 1.6e-9 at c = 1e6, moves this by 5e-10.
  (doseq [[a c] [[1e6 999999] [1e6 1000001] [999999 1e6] [1e6 990000] [1e5 99999]
                 [1000 999] [10 9] [5 1] [2 1] [1 3] [0.5 0.25]]]
    (let [A (beta/prior a 1) B (beta/prior c 1)]
      (is (close? (/ a (+ a c)) (beta/prob-greater A B) 1e-12) [a c :a-over-b])
      (is (close? (/ c (+ a c)) (beta/prob-greater B A) 1e-12) [a c :b-over-a]))))

(deftest b-s-cdf-switches-where-the-table-loses-digits
  ;; `prob-greater` reads B's cdf from the cumulative table over the central
  ;; range of B and from `beta-inc` beyond it (`augur.special/beta-logit-cdf`,
  ;; `beta-logit-central-range`). Each is pinned against the closed form on
  ;; both sides of the edge, so the switch is justified rather than moved:
  ;; over the body the table keeps 1e-12 relative where beta-inc, good to
  ;; (a + b) . 2e-15 relative, does not at c = 1e6; beyond the edge beta-inc
  ;; keeps 1e-12 relative in a deep tail where the table's leaves are under
  ;; its floor and it does not; and the two agree at the edge to within the
  ;; table's floor, so the switch is no jump.
  (doseq [c [5.0 999999.0]
          :let [w-s (central-edge c)
                tbl (sp/beta-logit-cdf c 1.0)
                noise (sp/beta-logit-noise c 1.0)
                mode (sp/beta-logit-mode c 1.0)
                table (fn [w] (sp/beta-logit-cdf-at tbl w))
                inc-cdf (fn [w] (sp/beta-inc c 1.0 (m/expit w)))
                truth (fn [w] (beta-c1-cdf c w))]]
    (doseq [w [(- mode 1.0) mode w-s]]
      (is (rel-close? 1e-12 (truth w) (table w)) [c w "the table over the body, to its edge"]))
    ;; the re-review's regression, at the cdf: beta-inc's relative error is
    ;; c . 2e-15 through the body, 2e-9 at c = 1e6, and the integral of it
    ;; moves Beta(1e6, 1) against Beta(999999, 1) by 6e-10
    (if (< c 1e5)
      (is (rel-close? 1e-12 (truth mode) (inc-cdf mode)) [c mode "beta-inc over the body, small c"])
      (is (not (rel-close? 1e-12 (truth mode) (inc-cdf mode))) [c mode "beta-inc over the body, concentrated"]))
    (is (<= (Math/abs (- (table w-s) (inc-cdf w-s))) noise) [c w-s "the methods agree at the edge to the table's floor"])
    ;; beyond the edge: a deep tail keeps its relative accuracy through
    ;; beta-inc, where the table does not; a concentrated B has G under
    ;; e^-15 there, so beta-inc's c . 2e-15 relative is under 1e-15 absolute,
    ;; which no 1e-12 probability can see
    (doseq [w [(- w-s 1.0) (- w-s 4.0)]]
      (if (< c 1e5)
        (is (rel-close? 1e-12 (truth w) (inc-cdf w)) [c w "beta-inc beyond the edge, deep tail: relative"])
        (is (<= (Math/abs (- (inc-cdf w) (truth w))) 1e-15) [c w "beta-inc beyond the edge, concentrated: absolute"])))
    (when (< c 1e5)
      (is (not (rel-close? 1e-12 (truth (- w-s 4.0)) (table (- w-s 4.0))))
          [c (- w-s 4.0) "the table beyond the edge, deep tail: it loses the digits beta-inc keeps"]))))

(deftest the-same-arm-is-a-coin-flip-whatever-its-shape
 (doseq [[a b] [[2 5] [1 1] [0.5 0.5] [1 1e6] [0.5 1e6] [1e6 1e6] [1e6 1]]]
   (is (close? 0.5 (beta/prob-greater (beta/prior a b) (beta/prior a b)) 1e-12) [a b])))

(deftest a-sharp-lower-tail-against-a-flat-arm
 ;; Beta(1, 1e6) against Beta(5, 1): P(A > B) integrates A's density
 ;; 1e6 (1-x)^(1e6-1) against B's cdf x^5: P(A > B) = 5 B(5, 1e6+1) = 5 . 4! / ((1e6+1)...(1e6+5)) = 1.2e-28,
 ;; and P(B > A) is its complement, which rounds to exactly 1.
 (let [a (beta/prior 1 1e6) b (beta/prior 5 1)
       p (* 5 (/ 24.0 (reduce * 1.0 (map (fn [k] (+ 1e6 k)) (range 1 6)))))]
   (is (close? p (beta/prob-greater a b) 1e-12))
   (is (close? (- 1.0 p) (beta/prob-greater b a) 1e-12))
   ;; An absolute tolerance alone is met by 0, by 1e-20 and by the truth
   ;; alike: the tiny probability is pinned in relative terms, and must exist.
   (let [ab (beta/prob-greater a b) ba (beta/prob-greater b a)]
     (is (and (pos? ab) (Double/isFinite (double ab))) [ab "the 1.2e-28 chance is positive and finite"])
     (is (rel-close? 1e-6 p ab) [p ab "relative to the closed form"])
     (is (rel-close? 1e-6 (- 1.0 p) ba) [(- 1.0 p) ba "the complement keeps the lost digit"]))))

(deftest ordinary-arms-match-the-exact-binomial-sum
 (doseq [[a b c d] [[2 1 1 2] [3 7 5 2] [15 7 9 13] [40 60 50 50] [7 3 4 6]]]
   (is (close? (exact-greater a b c d)
               (beta/prob-greater (beta/prior a b) (beta/prior c d)) 1e-12)
       [a b c d])))

(deftest the-cdf-resolves-deep-tails-relatively
  ;; Beta(a, 1)'s cdf is x^a in closed form, so the cdf `prob-greater`
  ;; evaluates for the other arm (`augur.special/beta-inc` at expit(w), at
  ;; this arm's nodes) can be pinned point by point far into its lower
  ;; tail, where the mass is 1e-20 to 1e-100 of the whole: an absolute
  ;; floor on a panel's mass lets a single rule stand in for a tail and loses
  ;; up to 1e-3 relative.
  (doseq [a [2 5 10]
          w (range -8.0 -32.0 -0.5)]
    (let [x (m/expit w)
          want (Math/pow x (double a))
          got (sp/beta-inc (double a) 1.0 x)]
      (is (and (pos? got) (Double/isFinite (double got))) [a w got "a deep-tail cdf exists"])
      (is (rel-close? 1e-10 want got) [a w want got "relative to x^a"])))
  ;; Two values verified independently: the regularized incomplete beta keeps
  ;; ~1e-15 relative error where the mass is 1e-20 and 1e-35.
  (is (rel-close? 1e-12 2.860752920016545E-20 (sp/beta-inc 5.0 1.0 (m/expit -9.0))))
  (is (rel-close? 1e-12 1.7988079419861563E-35 (sp/beta-inc 10.0 1.0 (m/expit -8.0)))))

(deftest comparisons-are-complementary-and-bounded
 (doseq [[a b c d] [[1e6 1 1 1e6] [1 1e6 5 1] [3 7 5 2] [0.5 0.5 2 5]
                    [1e6 1e6 1000001 1e6] [1e6 1e6 1e6 1000001]
                    [1e6 1e6 1e5 2e6] [0.1 0.1 0.1 0.1] [2 3 1e6 1]
                    [0.5 0.5 0.5 1e6]]]
   (let [p (beta/prob-greater (beta/prior a b) (beta/prior c d))
         q (beta/prob-greater (beta/prior c d) (beta/prior a b))]
     (is (<= 0.0 p 1.0) [a b c d :p p])
     (is (<= 0.0 q 1.0) [a b c d :q q])
     (is (< (Math/abs (- 1.0 (+ p q))) 1e-10) [a b c d p q]))))

(deftest evidence-fades-to-the-prior
  (let [p (beta/prior 2.0 3.0)
        q (beta/from-counts 30 40 p)]
    (is (= 40.0 (beta/evidence q)))
    (is (close? 2.0 (:a (beta/decay q 0.5 200)) 1e-12) "decay returns it to the prior")
    (is (close? 0.4 (beta/mean (beta/decay q 0.5 200)) 1e-12))
    (is (close? (:a (beta/decay q 0.9 5)) (:a (reduce (fn [x _] (beta/decay x 0.9 1)) q (range 5))) 1e-12)
        "five steps at once are five single steps")
    (is (close? 20.0 (beta/evidence (beta/decay q 0.5 1)) 1e-12))))

(deftest observing-outcomes
  (let [p (beta/jeffreys)]
    (is (= (beta/from-counts 1 1 p) (beta/observe p true {})))
    (is (= (beta/observe p true {}) (beta/observe nil true {:prior p})) "nil is the prior")
    (is (close? 2.5 (:a (beta/observe p 1.0 {:weight 2.0})) 1e-12))
    (is (close? 0.75 (:a (beta/observe p 0.25 {})) 1e-12) "a partial success")
    (is (= (beta/observe (beta/decay (post 3 4) 0.9 1) false {})
           (beta/observe (post 3 4) false {:forget 0.9}))
        "forgetting comes before the new outcome")
    (is (thrown? Exception (beta/observe p 1.5 {})))
    (is (thrown? Exception (beta/observe nil true {})))))

(deftest thompson-samples-are-replayable
  (let [st [12345.0 12345.0 12345.0 12345.0 12345.0 12345.0]
        p (post 14 20)
        [x st'] (beta/sample st p)
        draws (loop [st st n 0 acc []] (if (< n 4000) (let [[x st] (beta/sample st p)] (recur st (inc n) (conj acc x))) acc))]
    (is (= x (first (beta/sample st p))) "the same state, the same draw")
    (is (not= st st'))
    (is (close? (beta/mean p) (/ (reduce + draws) (count draws)) 0.01))))

;; --- whole-branch review regressions: small shapes and deep tails ---------------------------------

(deftest small-shape-arms-compare-by-the-closed-form
  ;; Beta(a, 1) against Beta(c, 1): P(A > B) = ∫ a x^(a-1) x^c dx = a / (a + c)
  ;; exactly, so Beta(0.01, 1) over Beta(0.02, 1) is 1/3 and its reverse 2/3.
  ;; Both densities are power laws running down to logit -4000, where the
  ;; log density's D fell to log 0 and both arms read NaN.
  (let [a (beta/prior 0.01 1) b (beta/prior 0.02 1)
        ab (beta/prob-greater a b) ba (beta/prob-greater b a)]
    (is (and (number? ab) (Double/isFinite (double ab))) [ab "P(A > B) is a finite number"])
    (is (and (number? ba) (Double/isFinite (double ba))) [ba "P(B > A) is a finite number"])
    (is (rel-close? 1e-9 (/ 1.0 3.0) ab) [ab "P(A > B) = a / (a + c) = 1/3"])
    (is (rel-close? 1e-9 (/ 2.0 3.0) ba) [ba "P(B > A) = c / (a + c) = 2/3"])
    ;; ten times smaller again: more than half of A's mass lies below the
    ;; w = -745 where expit underflows, so a cdf read through expit would
    ;; lose most of the integrand, not a tail of it
    (let [c (beta/prior 0.001 1) d (beta/prior 0.002 1)
          cd (beta/prob-greater c d) dc (beta/prob-greater d c)]
      (is (rel-close? 1e-9 (/ 1.0 3.0) cd) [cd "P(C > D) = 1/3"])
      (is (rel-close? 1e-9 (/ 2.0 3.0) dc) [dc "P(D > C) = 2/3"]))))

(deftest the-deep-tail-cdf-is-read-at-the-logit
  ;; Beta(0.02, 1)'s cdf is x^0.02: at w = -800 it is e^(-800 . 0.02) =
  ;; 1.1253517471925912e-7, but x = expit(-800) underflows to 0 and a cdf read
  ;; through expit returned 0. Its mirror, Beta(1, 0.02) at w = 800, has the
  ;; same upper-tail mass; both are read at the logit, never through expit.
  (let [want 1.1253517471925912E-7
        got #(vector %1 %2)]
    (is (rel-close? 1e-12 want (sp/beta-inc-at-logit 0.02 1.0 -800.0))
        (got (sp/beta-inc-at-logit 0.02 1.0 -800.0) "Beta(0.02, 1) cdf at w = -800"))
    (is (rel-close? 1e-12 want (sp/beta-sf-at-logit 1.0 0.02 800.0))
        (got (sp/beta-sf-at-logit 1.0 0.02 800.0) "Beta(1, 0.02) upper tail at w = 800"))
    ;; the cdf and sf near 1 carry the same mass in their last digits: a
    ;; double 1.1e-7 under 1 resolves it to about 1e-9 relative, no better
    (is (rel-close? 1e-6 want (- 1.0 (sp/beta-inc-at-logit 1.0 0.02 800.0)))
        (got (- 1.0 (sp/beta-inc-at-logit 1.0 0.02 800.0)) "Beta(1, 0.02) cdf at w = 800 is 1 less the same mass"))
    (is (rel-close? 1e-6 want (- 1.0 (sp/beta-sf-at-logit 0.02 1.0 -800.0)))
        (got (- 1.0 (sp/beta-sf-at-logit 0.02 1.0 -800.0)) "Beta(0.02, 1) sf at w = -800 is 1 less the same mass"))
    (is (zero? (sp/beta-inc-at-logit 1.0 0.02 -800.0)) "Beta(1, 0.02)'s lower tail there is 0, not NaN")
    (is (zero? (sp/beta-sf-at-logit 0.02 1.0 800.0)) "Beta(0.02, 1)'s upper tail there is 0, not NaN")
    (is (= 0.0 (sp/beta-inc-at-logit 0.02 1.0 ##-Inf)))
    (is (= 1.0 (sp/beta-inc-at-logit 0.02 1.0 ##Inf)))
    (is (= 1.0 (sp/beta-sf-at-logit 0.02 1.0 ##-Inf)))
    (is (Double/isNaN (sp/beta-inc-at-logit 0.02 1.0 ##NaN)))
    (is (Double/isNaN (sp/beta-sf-at-logit 0.02 1.0 ##NaN)))))

(deftest the-logit-cdf-agrees-with-the-incomplete-beta-where-both-are-defined
  ;; In the body and the lower tail expit(w) is representable and the two
  ;; routes must agree to the incomplete beta's own accuracy, so switching
  ;; `prob-greater`'s far tail to the logit route changes nothing there.
  (doseq [[a b] [[0.02 1.0] [1.0 0.02] [5.0 1.0] [3.0 7.0] [1e6 1.0] [0.5 0.5] [2.0 0.1]]
          w [-60.0 -30.0 -8.0 -2.0 -0.5 0.0]]
    (let [via-x (sp/beta-inc a b (m/expit w)) via-w (sp/beta-inc-at-logit a b w)]
      (is (and (number? via-w) (Double/isFinite (double via-w))) [a b w via-w])
      (is (<= (Math/abs (- via-w via-x)) (* 1e-12 (Math/max via-x 1e-300)))
          [a b w via-x via-w "below 0 the two routes agree"])))
  ;; Above 0 the old route read 1 - expit(w), which rounds away: Beta(1, b)'s
  ;; cdf is 1 - σ(-w)^b in closed form, and the logit route meets it where
  ;; expit does not (w = 60: expit is exactly 1, the cdf is 0.6988).
  (doseq [[a b w] [[1.0 0.02 25.0] [1.0 0.02 60.0] [1.0 2.0 8.0]]
          :let [tail (Math/pow (m/expit (- w)) b)]]
    (is (rel-close? 1e-12 (- 1.0 tail) (sp/beta-inc-at-logit a b w))
        [a b w (sp/beta-inc-at-logit a b w) (- 1.0 tail) "Beta(1, b) cdf = 1 - σ(-w)^b"])
    (is (rel-close? 1e-12 tail (sp/beta-sf-at-logit a b w))
        [a b w (sp/beta-sf-at-logit a b w) tail "its upper tail, resolved however small"]))
  (doseq [[a w] [[5.0 8.0] [0.02 40.0] [1e6 25.0]]
          :let [want (Math/pow (m/expit w) a)]]
    (is (rel-close? 1e-9 want (sp/beta-inc-at-logit a 1.0 w))
        [a w (sp/beta-inc-at-logit a 1.0 w) want "Beta(a, 1) cdf = σ(w)^a"])))

(deftest state-is-edn
  (let [p (beta/observe (post 3 7) true {:forget 0.95})]
    (is (= p (clojure.edn/read-string (pr-str p))))
    (is (= {:mean (beta/mean p) :interval (beta/interval p 0.9) :evidence (beta/evidence p)}
           (beta/explain p 0.9)))))

;; --- PR #2 review regressions: small shapes, slow tails, degenerate arms ---------------------------

(deftest a-uniform-arm-gives-the-other-arms-mean
  ;; Against a uniform U, P(A > U) = E[A] = a / (a + b) and P(U > B) = 1 - E[B]
  ;; = b / (a + b), exactly, whatever the shapes. Beta(1000, 0.001) is a point
  ;; mass at 1 all but 1e-6 of the way: P(U > B) read 1.58e-9 for the 1e-6,
  ;; as the cdf table had lost the mass below B's mode. The small probability
  ;; is pinned relative to itself, the large one absolutely.
  (let [u (beta/prior 1 1)]
    (doseq [[a b] [[1000.0 0.001] [1e6 0.001] [0.001 1000.0] [100.0 0.001] [0.001 100.0] [3.0 7.0]]
            :let [B (beta/prior a b)
                  mean (/ a (+ a b))
                  tail (/ b (+ a b))]]
      (is (rel-close? 1e-9 tail (beta/prob-greater u B)) [a b :u-over-b tail (beta/prob-greater u B)])
      (is (close? mean (beta/prob-greater B u) 1e-12) [a b :b-over-u mean (beta/prob-greater B u)]))))

(deftest slowly-decaying-tails-are-resolved
  ;; A tail decaying at a rate of 0.02 or less is tens of thousands of logits
  ;; long, and a rule and its two halves spread over it miss a feature one
  ;; logit wide near 0 in the same way and agree: P(Beta(0.001, 0.001) > U)
  ;; read 0.500346 for 1/2. Closed forms: E[A] against a uniform, and
  ;; Beta(1, b) against Beta(1, d), whose 1 - p are Beta(b, 1) and Beta(d, 1),
  ;; P(A > B) = P(1 - B > 1 - A) = d / (b + d).
  (let [u (beta/prior 1 1)]
    (doseq [[a b] [[0.001 0.001] [0.01 0.01] [1.0 0.001] [100.0 0.001] [0.001 5.0] [0.02 0.02]]]
      (is (close? (/ a (+ a b)) (beta/prob-greater (beta/prior a b) u) 1e-12) [a b :a-over-u])
      (is (close? (/ b (+ a b)) (beta/prob-greater u (beta/prior a b)) 1e-12) [a b :u-over-a])))
  (doseq [[b d] [[0.001 0.002] [0.02 0.01] [0.001 1.0]]]
    (is (close? (/ d (+ b d)) (beta/prob-greater (beta/prior 1 b) (beta/prior 1 d)) 1e-12) [b d])))

(deftest small-shape-comparisons-stay-inside-their-budget
  ;; Beta(100, 0.001) against a uniform took 12.5 s and spent the whole
  ;; 20000-leaf budget; Beta(0.5, 1e5) against Beta(3.5, 99997.5) 1.26 s.
  ;; Pinned by a generous wall clock (each runs in milliseconds now), and by
  ;; the answer where it is known.
  (let [t0 (System/nanoTime)
        p (beta/prob-greater (beta/prior 100 0.001) (beta/prior 1 1))
        q (beta/prob-greater (beta/prior 0.5 1e5) (beta/prior 3.5 99997.5))
        ms (/ (- (System/nanoTime) t0) 1e6)]
    (is (close? (/ 100.0 100.001) p 1e-12))
    (is (< 0.0 q 1.0) q)
    (is (< ms 2000.0) [ms "both comparisons in well under two seconds"])))

(deftest degenerate-arms-are-point-masses
  ;; An infinite shape is the limit of the beta: Beta(inf, b) is a point mass
  ;; at 1 and Beta(a, inf) one at 0. A point mass at 1 beats any arm with
  ;; mass below 1 (it read 0.0); ties between point masses count half, as
  ;; the same posterior against itself does, so P(A > B) + P(B > A) = 1.
  (let [one (beta/prior 1 1) hi {:kind :beta :a ##Inf :b 2.0} lo {:kind :beta :a 2.0 :b ##Inf}]
    (is (= 1.0 (beta/prob-greater hi one)))
    (is (= 0.0 (beta/prob-greater one hi)))
    (is (= 0.0 (beta/prob-greater lo one)))
    (is (= 1.0 (beta/prob-greater one lo)))
    (is (= 1.0 (beta/prob-greater hi lo)))
    (is (= 0.0 (beta/prob-greater lo hi)))
    (is (= 0.5 (beta/prob-greater hi {:a ##Inf :b 7.0})) "two point masses at 1 tie")
    (is (= 0.5 (beta/prob-greater lo {:a 3.0 :b ##Inf})) "two point masses at 0 tie"))
  (testing "shapes that are no distribution are refused"
    (doseq [bad [{:a ##Inf :b ##Inf} {:a 0.0 :b 1.0} {:a -1.0 :b 1.0} {:a ##NaN :b 1.0} {:a 1.0 :b nil}]]
      (is (thrown-with-msg? Exception #"prob-greater" (beta/prob-greater bad (beta/prior 1 1))) bad)
      (is (thrown-with-msg? Exception #"prob-greater" (beta/prob-greater (beta/prior 1 1) bad)) bad))))
