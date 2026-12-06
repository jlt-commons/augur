(ns augur.logit-test
  (:require [augur.math :as m]
            [augur.logit :as logit]
            [augur.score :as score]
            [clojure.edn]
            [clojure.test :refer [deftest is testing]]))

(defn- synthetic [n seed]
  ;; onsets more likely where x1 is high, unrelated to x2
  (let [g (m/rng seed)]
    (vec (for [_ (range n)]
           (let [x1 (m/normal! g) x2 (m/normal! g)
                 p (m/expit (+ -3.0 (* 1.5 x1)))]
             {:x (double-array [1.0 x1 x2]) :y (< (m/next-double! g) p) :w 1.0})))))

(deftest fits-a-logistic-hazard
  (let [rows (synthetic 4000 1)
        beta (logit/fit rows 3 {:prior 1.0})]
    (is (< 1.2 (aget beta 1) 1.8) (vec beta))
    (is (< (Math/abs (aget beta 2)) 0.2) (vec beta))
    (testing "a warm start converges to the same place"
      (let [b2 (logit/fit rows 3 {:prior 1.0 :start beta :iterations 2})]
        (is (< (Math/abs (- (aget b2 1) (aget beta 1))) 1e-3))))))

(deftest stays-finite-on-rare-separable-events
  ;; few positives, many inputs on large scales, one that separates the
  ;; positives: the fit must not run away, even from a bad start
  (let [g (m/rng 4)
        rows (vec (for [i (range 3000)]
                    (let [y (< i 30)
                          xs (concat [1.0 (if y 3.0 0.0)]
                                     (for [_ (range 60)] (* 50.0 (m/normal! g))))]
                      {:x (double-array xs) :y y :w (if y 1.0 6.7)})))
        cold (logit/fit rows 62 {:prior 2.0})
        ;; warm-started far from the answer, as a yearly refit can be
        warm (logit/fit rows 62 {:prior 2.0 :start (double-array 62 3.0)})
        ps (map #(logit/predict warm (:x %)) rows)]
    (is (every? #(not (Double/isNaN %)) warm))
    (is (every? #(<= 0.0 % 1.0) ps))
    (is (> (score/auc ps (map :y rows)) 0.9))
    (is (< (Math/abs (- (logit/predict cold (:x (rows 0))) (logit/predict warm (:x (rows 0))))) 1e-3)
        "a bad start ends where a cold one does")))

(deftest horseshoe-like-shrinkage
  ;; one strong input among many weak ones: the adaptive penalty keeps the
  ;; strong coefficient nearer its value and shrinks the rest at least as hard
  (let [g (m/rng 37)
        k 21
        rows (vec (for [_ (range 3000)]
                    (let [x (double-array (cons 1.0 (repeatedly (dec k) #(m/normal! g))))]
                      {:x x :y (< (m/next-double! g) (m/expit (+ -3.0 (* 1.2 (aget x 1))))) :w 1.0})))
        ridge (logit/fit rows k {:prior 100.0})
        hs (logit/fit-shrunk rows k {:prior 100.0})
        noise (fn [^doubles b] (reduce + (map #(Math/abs (aget b %)) (range 2 k))))]
    (is (> (aget hs 1) (aget ridge 1)) "the signal is freed")
    (is (< (Math/abs (- 1.2 (aget hs 1))) (Math/abs (- 1.2 (aget ridge 1)))))
    (is (<= (noise hs) (* 1.05 (noise ridge))) "the noise no less shrunk")))

(deftest raw-scale-priors-for-rare-patterns
  ;; an indicator on in a handful of rows, all of them onsets: standardized,
  ;; its prior weakens with its spread and the few rows set it; on its own
  ;; scale the prior holds it near zero until outcomes accumulate
  (let [rows (fn [n-on]
               (vec (for [i (range 4000)]
                      (let [on? (< i n-on)]
                        {:x (double-array [1.0 (if on? 1.0 0.0)]) :y (or on? (< (mod i 50) 1)) :w 1.0}))))
        few (rows 3)
        std (logit/fit few 2 {:prior 10.0})
        raw (logit/fit few 2 {:prior 10.0 :raw #{1}})]
    (is (> (aget std 1) 2.0) (vec std))
    (is (< (Math/abs (aget raw 1)) 0.4) (vec raw))
    (testing "a pattern never on in the rows moves nothing either way"
      (let [none (rows 0)]
        (is (== 0.0 (aget (logit/fit none 2 {:prior 10.0 :raw #{1}}) 1)))
        (is (== 0.0 (aget (logit/fit none 2 {:prior 10.0}) 1)))))
    (testing "with many rows the data win on either scale"
      (let [many (rows 1500)]
        (is (> (aget (logit/fit many 2 {:prior 10.0 :raw #{1}}) 1) 3.0))))
    (testing "the intercept and the other inputs are as before"
      (let [rows3 (mapv (fn [r i] (update r :x #(double-array (concat % [(Math/sin i)])))) (synthetic 2000 9) (range))
            a (logit/fit rows3 4 {:prior 10.0})
            b (logit/fit rows3 4 {:prior 10.0 :raw #{}})]
        (is (= (vec a) (vec b)))))))

(deftest coefficients-store-as-edn
  (let [rows (synthetic 400 3)
        beta (logit/fit rows 3 {:prior 1.0})
        state (logit/->state beta)]
    (is (= state (clojure.edn/read-string (pr-str state))))
    (is (= (vec beta) (vec (logit/<-state state))))
    (is (= (logit/predict beta (:x (first rows))) (logit/predict state (vec (:x (first rows)))))
        "predict takes either form")
    (is (thrown? Exception (logit/fit rows 3 {})) ":prior is required")))

(deftest offsets-are-fixed-parts-of-the-linear-predictor
  ;; y depends on x1 and a known per-row offset; fitting with the offset
  ;; recovers the same slope as fitting it as an input whose coefficient is 1
  (let [g (m/rng 7)
        rows (vec (for [_ (range 4000)]
                    (let [x1 (m/normal! g) o (* 2.0 (m/normal! g))
                          p (m/expit (+ -2.0 (* 1.0 x1) o))]
                      {:x (double-array [1.0 x1]) :o o :y (< (m/next-double! g) p) :w 1.0})))
        with (logit/fit rows 2 {:prior 0.01})
        without (logit/fit (map #(dissoc % :o) rows) 2 {:prior 0.01})]
    (is (< 0.85 (aget with 1) 1.15) (vec with))
    (is (< -2.2 (aget with 0) -1.8) (vec with))
    (testing "ignoring the offset attenuates the slope"
      (is (< (aget without 1) (aget with 1))))
    (testing "predict adds the offset"
      (is (< (Math/abs (- (logit/predict with [1.0 0.5] 1.5)
                          (m/expit (+ (aget with 0) (* 0.5 (aget with 1)) 1.5))))
             1e-12)))))

(deftest the-prior-precision-can-be-estimated
  ;; coefficients drawn with precision 4 on standardized inputs: the
  ;; evidence (Laplace EM) step finds it from either side
  (let [g (m/rng 11)
        k 9
        truth (double-array (cons -2.0 (repeatedly (dec k) #(* 0.5 (m/normal! g)))))
        rows (vec (for [_ (range 6000)]
                    (let [x (double-array (cons 1.0 (repeatedly (dec k) #(m/normal! g))))]
                      {:x x :y (< (m/next-double! g) (logit/predict truth x)) :w 1.0})))
        from-weak (logit/fit-evidence rows k {:prior 0.01 :rounds 30})
        from-strong (logit/fit-evidence rows k {:prior 1000.0 :rounds 30})]
    (is (< 1.0 (:prior from-weak) 16.0) (:prior from-weak))
    (is (< (Math/abs (- (Math/log (:prior from-weak)) (Math/log (:prior from-strong)))) 0.05)
        [(:prior from-weak) (:prior from-strong)])
    (testing "the coefficients are the fit at the estimated prior"
      (is (< (reduce max (map #(Math/abs (- %1 %2)) (:beta from-weak)
                              (logit/fit rows k {:prior (:prior from-weak)})))
             1e-3))))
  (is (thrown? Exception (logit/fit-evidence [] 2 {:prior 1.0})) "needs :rounds"))

(deftest one-evidence-step
  (let [g (m/rng 12)
        rows (vec (for [_ (range 2000)]
                    (let [x (double-array [1.0 (m/normal! g) (m/normal! g) (m/normal! g)])]
                      {:x x :y (< (m/next-double! g) (logit/predict (double-array [-2.0 0.5 -0.3 0.0]) x)) :w 1.0 :o 0.1})))
        beta (logit/fit rows 4 {:prior 10.0})
        step (logit/evidence-step rows 4 beta 10.0)]
    (is (= step (:prior (logit/fit-evidence rows 4 {:prior 10.0 :rounds 1})))
        "fit-evidence's first round is a fit then this step")
    (is (< 0.0 step 1e6))))

;; --- :intercept false and :prior-mean (bnm-z62, the food shadow's F1) ---

(defn- level-world
  "Rows whose outcome has a strong constant level (log odds +1.5) and two
  inputs that are noise."
  [seed n]
  (let [g (m/rng seed)]
    (vec (for [_ (range n)]
           (let [a (m/normal! g) b (m/normal! g)]
             {:x [a b] :y (< (m/next-double! g) (m/expit 1.5)) :w 1.0})))))

(deftest without-an-intercept-there-are-only-the-inputs-coefficients
  (let [beta (logit/fit (level-world 1 400) 2 {:prior 16.0 :intercept false :raw #{0 1}})]
    (is (= 2 (alength ^doubles beta)))))

(deftest without-an-intercept-a-level-is-not-absorbed
  ;; inputs that read 0 everywhere carry nothing, so the coefficients stay
  ;; at the prior means however strong the level is
  (let [rows (mapv #(assoc % :x [0.0 0.0]) (level-world 2 400))
        beta (logit/fit rows 2 {:prior 16.0 :intercept false :raw #{0 1} :prior-mean [0.10 0.15]})]
    (is (< (Math/abs (- (aget ^doubles beta 0) 0.10)) 1e-12) (vec beta))
    (is (< (Math/abs (- (aget ^doubles beta 1) 0.15)) 1e-12) (vec beta))))

(deftest with-no-rows-the-coefficients-are-the-prior-means
  (let [beta (logit/fit [] 2 {:prior 16.0 :intercept false :raw #{0 1} :prior-mean [0.10 0.15]})]
    (is (= [0.10 0.15] (mapv #(/ (Math/round (* 1e12 (double %))) 1e12) beta)) (vec beta))))

(deftest duplicated-rows-at-half-weight-fit-the-same
  (let [rows (level-world 3 300)
        twice (vec (mapcat (fn [r] [(assoc r :w 0.5) (assoc r :w 0.5)]) rows))
        o {:prior 16.0 :intercept false :raw #{0 1} :prior-mean [0.10 0.15]}
        a (logit/fit rows 2 o) b (logit/fit twice 2 o)]
    (dotimes [j 2] (is (< (Math/abs (- (aget ^doubles a j) (aget ^doubles b j))) 1e-9) [(vec a) (vec b)]))))

(deftest without-an-intercept-a-signal-is-learned-through-the-origin
  ;; y's log odds are 0.8 a with no level: the fit recovers the slope, with
  ;; a weak prior
  (let [g (m/rng 4)
        rows (vec (for [_ (range 4000)]
                    (let [a (m/normal! g)] {:x [a] :y (< (m/next-double! g) (m/expit (* 0.8 a))) :w 1.0})))
        beta (logit/fit rows 1 {:prior 0.01 :intercept false})]
    (is (< (Math/abs (- (aget ^doubles beta 0) 0.8)) 0.1) (vec beta))))

(deftest the-prior-mean-pulls-an-intercept-model-s-slopes-too
  ;; with an intercept, :prior-mean sets the slopes' prior means (index 0,
  ;; the intercept, stays free)
  (let [rows (mapv #(assoc % :x [1.0 0.0]) (level-world 5 50))
        beta (logit/fit rows 2 {:prior 16.0 :prior-mean [0.0 0.3]})]
    (is (< (Math/abs (- (aget ^doubles beta 1) 0.3)) 1e-9) (vec beta))))
