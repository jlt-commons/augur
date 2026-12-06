(ns augur.calibrate-test
  (:require [augur.calibrate :as cal]
            [clojure.edn]
            [clojure.test :refer [deftest is testing]]))

;; standalone learning is bounded by a cap the caller chooses: cal/defaults
;; carries none, so these tests say :max-keys 2 themselves
(def opts (assoc cal/defaults :max-keys 2))

(defn- thrown-by
  "The exception (f) throws, as {:message :data}; nil if it returns a value."
  [f]
  (try (f) nil (catch Exception e {:message (ex-message e) :data (ex-data e)})))

(defn- close? [expected actual tol]
  (< (Math/abs (- (double expected) (double actual))) tol))

(deftest overconfidence-is-learned-away
  ;; forecasts of 0.9 that come true half the time
  (let [outcomes (for [i (range 200)] {:key :violence :p 0.9 :outcome (even? i)})
        c (cal/learn {} outcomes opts)]
    (is (< 0.45 (cal/calibrate c :violence 0.9 cal/defaults) 0.55))
    (is (= 0.3 (cal/calibrate c :protest 0.3 cal/defaults)) "an unseen channel passes through")
    (is (= 0.03 (cal/calibrate c :violence 0.03 cal/defaults)) "an empty bin keeps the raw value")))

(deftest pool-adjacent-violators
  (testing "the weighted least-squares nondecreasing fit"
    (is (= [1.0 2.5 2.5 4.0] (cal/isotonic [1.0 3.0 2.0 4.0] [1.0 1.0 1.0 1.0])))
    (is (= [1.0 2.25 2.25] (cal/isotonic [1.0 3.0 2.0] [1.0 1.0 3.0])))
    (is (= [2.0 2.0 2.0] (cal/isotonic [3.0 2.0 1.0] [1.0 1.0 1.0])))
    (is (= [] (cal/isotonic [] [])))))

(deftest calibration-is-monotone
  ;; forecasts of 0.45 come true 60% of the time, forecasts of 0.65 only 30%:
  ;; the calibrated map may not rank the higher forecast lower
  (let [outcomes (concat (for [i (range 100)] {:key :violence :p 0.45 :outcome (< (mod i 10) 6)})
                         (for [i (range 100)] {:key :violence :p 0.65 :outcome (< (mod i 10) 3)}))
        c (cal/learn {} outcomes opts)]
    (is (<= (cal/calibrate c :violence 0.45 cal/defaults) (cal/calibrate c :violence 0.65 cal/defaults)))
    (is (< 0.35 (cal/calibrate c :violence 0.45 cal/defaults) 0.5) "the two pooled")))

(deftest isotonic-recalibration-map
  ;; forecasts of 0.1 come true 20% of the time, of 0.5 30%, of 0.9 30%
  (let [pairs (concat (for [i (range 10)] [0.1 (< i 2)]) (for [i (range 10)] [0.5 (< i 3)])
                      (for [i (range 10)] [0.9 (< i 3)]))
        f (cal/isotonic-map (map first pairs) (map second pairs))]
    (is (< (Math/abs (- 0.2 (f 0.1))) 1e-12))
    (is (< (Math/abs (- 0.3 (f 0.9))) 1e-12))
    (is (< (Math/abs (- 0.2 (f 0.3))) 1e-12) "between forecasts, the step below")
    (is (< (Math/abs (- 0.2 (f 0.01))) 1e-12) "below the lowest, the lowest step")))

(deftest isotonic-recalibration-pools-identical-forecasts
  ;; the same forecast seen right once and wrong once is one observation
  ;; of 0.5, whichever row came first
  (let [f (cal/isotonic-map [0.5 0.5] [false true])
        g (cal/isotonic-map [0.5 0.5] [true false])]
    (is (= 0.5 (f 0.5) (g 0.5))))
  ;; a tie among distinct forecasts: 0.3 (1 of 2), 0.5 (1 of 2) and 0.7
  ;; (2 of 2) are monotone as group means, so the fit is the step through
  ;; them however the tied rows were ordered; row by row, a 0 before a 1
  ;; at 0.5 would pool the 0.3 group down to a third
  (let [mk (fn [ys] (cal/isotonic-map [0.3 0.3 0.5 0.5 0.7 0.7] ys))
        h (mk [true false false true true true])
        i (mk [true false true false true true])
        steps [[0.0 0.5] [0.3 0.5] [0.4 0.5] [0.5 0.5] [0.7 1.0] [1.0 1.0]]]
    (is (= steps (map (fn [p] [p (h p)]) (map first steps))))
    (is (= steps (map (fn [p] [p (i p)]) (map first steps))))))

(deftest logistic-recalibration
  ;; overconfident forecasts: the truth is half as extreme on the logit scale
  (let [logit #(Math/log (/ % (- 1.0 %)))
        sigm #(/ 1.0 (+ 1.0 (Math/exp (- %))))
        ps (for [i (range 2000)] (sigm (- (* 6.0 (/ (mod i 100) 100.0)) 3.0)))
        ys (for [[i p] (map-indexed vector ps)] (< (mod (* i 7919) 1000) (* 1000 (sigm (* 0.5 (logit p))))))
        f (cal/logistic-map ps ys)]
    (testing "pulls extreme forecasts in, and keeps their order"
      (is (< (f 0.95) 0.9))
      (is (> (f 0.05) 0.1))
      (is (< (f 0.3) (f 0.31))))))

(deftest the-table-is-edn-and-forgets
  (let [o (fn [p y] {:key [:gate :x] :p p :outcome y})
        c (cal/learn nil [(o 0.3 true) (o 0.3 false)] opts)
        c2 (cal/learn c [] opts)]
    (is (= c (clojure.edn/read-string (pr-str c))))
    (is (= 2.0 (reduce + (get-in c [[:gate :x] :n]))))
    (is (< (Math/abs (- 1.8 (reduce + (get-in c2 [[:gate :x] :n])))) 1e-12) "a batch discounts the old counts by :forget")))

(deftest learning-needs-a-positive-integer-cap
  (testing "cal/defaults carries no cap: the bound is the caller's"
    (is (not (contains? cal/defaults :max-keys))))
  (testing "a missing cap throws, and names it"
    (doseq [o [cal/defaults (dissoc opts :max-keys) nil]]
      (let [{:keys [message data]} (thrown-by #(cal/learn {} [] o))]
        (is (re-find #":max-keys" (str message)) (pr-str o))
        (is (= {:max-keys (get o :max-keys)} data) (pr-str o)))))
  (testing "a cap that is not a positive integer throws"
    (doseq [bad [0 -1 1.5 2.0 "2" true]]
      (is (= {:max-keys bad} (:data (thrown-by #(cal/learn {} [] (assoc opts :max-keys bad))))) (pr-str bad))))
  (testing "the cap is checked on every call, a batch of one or none"
    (is (some? (thrown-by #(cal/learn {} [{:key :a :p 0.3 :outcome true}] (dissoc opts :max-keys)))))
    (is (some? (thrown-by #(cal/learn {:a {}} [] (dissoc opts :max-keys)))))))

(deftest learning-is-bounded-by-the-cap
  (let [o (fn [k p y] {:key k :p p :outcome y})
        full (cal/learn {} [(o :a 0.3 true) (o :b 0.7 false)] opts)]
    (testing "a table may hold exactly :max-keys keys"
      (is (= #{:a :b} (set (keys full))))
      (is (= 1.0 (get-in full [:a :n 5])) "one forecast of 0.3, in the bin ending 0.3")
      (is (= 1.0 (get-in full [:b :n 9])) "one forecast of 0.7, in the bin ending 0.7")
      (is (= 0.0 (get-in full [:b :pos 9])) "and it did not come true"))
    (testing "an empty batch at the cap only decays: no key is lost"
      (let [decayed (cal/learn full [] opts)]
        (is (= #{:a :b} (set (keys decayed))))
        (is (close? 0.9 (get-in decayed [:a :n 5]) 1e-12)) "the count discounted by :forget once"))
    (testing "a full table keeps learning the keys it has"
      (let [again (cal/learn full [(o :a 0.3 false) (o :b 0.7 true) (o :a 0.3 true)] opts)]
        (is (= #{:a :b} (set (keys again))))
        (is (close? 2.9 (get-in again [:a :n 5]) 1e-12)) "decayed once, then two more"
        (is (close? 1.9 (get-in again [:a :pos 5]) 1e-12)) "the first came true, then one of two"
        (is (close? 1.9 (get-in again [:b :n 9]) 1e-12))
        (is (close? 1.0 (get-in again [:b :pos 9]) 1e-12)) "decayed nothing, then one came true"))
    (testing "one key too many throws, and folds nothing away"
      (let [{:keys [message data]} (thrown-by #(cal/learn full [(o :a 0.3 true) (o :c 0.9 true)] opts))]
        (is (= {:max-keys 2 :keys 3} data))
        (is (re-find #":c" (str message)) "the message names the new key"))
      (testing "and the table it was given is as it was"
        (is (= #{:a :b} (set (keys full))))
        (is (= 1.0 (get-in full [:a :n 5])))))
    (testing "a batch of new keys alone may exceed the cap"
      (let [{:keys [data]} (thrown-by #(cal/learn {} [(o :a 0.3 true) (o :b 0.7 true) (o :c 0.9 true)] opts))]
        (is (= {:max-keys 2 :keys 3} data))))
    (testing "a table already over a lowered cap throws too, even on an empty batch"
      (is (= {:max-keys 1 :keys 2} (:data (thrown-by #(cal/learn full [] (assoc opts :max-keys 1)))))))
    (testing "an empty batch under a cap of 1 is fine"
      (is (= {} (cal/learn nil [] (assoc opts :max-keys 1)))))))

(def ^:private overconfident
  "A table whose well-seen bins come true at half their raw probability,
  with a thin bin above them: 3 forecasts near 0.45, none come true."
  (let [edges (:edges cal/defaults)
        bins (count edges)
        center (fn [i] (/ (+ (if (zero? i) 0.0 (nth edges (dec i))) (nth edges i)) 2.0))
        n (assoc (vec (repeat bins 0.0)) 3 200.0 4 200.0 5 200.0 6 200.0 7 3.0)]
    {:k {:pos (vec (for [i (range bins)] (if (< 2 i 7) (* 0.5 (center i) (nth n i)) 0.0)))
         :n n}}))

(deftest the-default-prior-is-the-raw-probability
  ;; the option leaves every existing caller's numbers as they were
  (doseq [p [0.03 0.12 0.25 0.35 0.45 0.55 0.9]]
    (is (= (cal/calibrate overconfident :k p cal/defaults)
           (cal/calibrate overconfident :k p (assoc cal/defaults :prior :raw))))))

(deftest a-thin-bin-borrows-its-populated-neighbours-calibration
  (let [nb (assoc cal/defaults :prior :neighbour)
        raw (cal/calibrate overconfident :k 0.45 cal/defaults)
        borrowed (cal/calibrate overconfident :k 0.45 nb)]
    (testing "on the raw prior the thin bin keeps most of the raw probability"
      (is (< 0.3 raw)))
    (testing "on the neighbour prior it is shrunk toward half, as the bins below come true"
      (is (< borrowed 0.25))
      (is (< borrowed raw)))
    (testing "a well-seen bin is its own evidence either way, up to pooling with a thin one above"
      (is (close? (cal/calibrate overconfident :k 0.35 cal/defaults) (cal/calibrate overconfident :k 0.35 nb) 0.01)))
    (testing "still nondecreasing across the bins"
      ;; at the bins' centres; within a bin's edges the raw prior moves with
      ;; p on either prior, which is not this option's to change
      (let [edges (:edges cal/defaults)
            ps (for [i (range (count edges))] (/ (+ (if (zero? i) 0.0 (nth edges (dec i))) (nth edges i)) 2.0))
            qs (map #(cal/calibrate overconfident :k % nb) ps)]
        (is (every? (fn [[a b]] (<= a (+ b 1e-12))) (partition 2 1 qs)))))
    (testing "with no populated bin there is nothing to borrow: the raw prior"
      (let [thin {:k {:pos (vec (repeat 14 0.0)) :n (assoc (vec (repeat 14 0.0)) 7 3.0)}}]
        (is (= (cal/calibrate thin :k 0.45 cal/defaults) (cal/calibrate thin :k 0.45 nb)))))
    (testing "an unseen key passes through"
      (is (= 0.45 (cal/calibrate overconfident :other 0.45 nb))))))

(defn- random-table
  "A key's table of `bins` bins with random counts, some bins empty or thin."
  [^java.util.Random rng bins]
  (let [n (vec (for [_ (range bins)] (case (.nextInt rng 3) 0 0.0 1 (* 5.0 (.nextDouble rng)) (* 300.0 (.nextDouble rng)))))]
    {:k {:n n :pos (mapv #(* % (.nextDouble rng)) n)}}))

(deftest the-centre-bin-prior-is-monotone-at-every-edge
  (let [edges (:edges cal/defaults)
        modes (for [prior [:raw :neighbour]] (assoc cal/defaults :prior prior :bin-prior :center))]
    (testing "the reported regression: 0.10 calibrated above 0.11 on the query's own prior"
      (is (> (cal/calibrate overconfident :k 0.10 cal/defaults) (cal/calibrate overconfident :k 0.11 cal/defaults))
          "legacy behaviour, kept by default")
      (is (<= (cal/calibrate overconfident :k 0.10 (assoc cal/defaults :bin-prior :center))
              (cal/calibrate overconfident :k 0.11 (assoc cal/defaults :bin-prior :center)))))
    (testing "every edge and the point just above it, on random tables and both priors"
      (let [rng (java.util.Random. 42)]
        (dotimes [_ 200]
          (let [t (random-table rng (count edges))]
            (doseq [o modes
                    e (butlast edges)]
              (is (<= (cal/calibrate t :k e o) (+ 1e-12 (cal/calibrate t :k (+ e 1e-9) o)))
                  (str "edge " e " " (:prior o))))))))
    (testing "across the whole range"
      (let [rng (java.util.Random. 7)
            ps (map #(/ % 1000.0) (range 1 1000))]
        (dotimes [_ 50]
          (let [t (random-table rng (count edges))]
            (doseq [o modes]
              (let [qs (map #(cal/calibrate t :k % o) ps)]
                (is (every? (fn [[a b]] (<= a (+ b 1e-12))) (partition 2 1 qs)))))))))))

(deftest the-legacy-bin-prior-is-the-default
  (let [rng (java.util.Random. 3)]
    (dotimes [_ 50]
      (let [t (random-table rng 14)]
        (doseq [prior [:raw :neighbour]
                p [0.01 0.1 0.11 0.33 0.5 0.77 0.99]]
          (is (= (cal/calibrate t :k p (assoc cal/defaults :prior prior))
                 (cal/calibrate t :k p (assoc cal/defaults :prior prior :bin-prior :query)))))))))
