(ns augur.ledger-test
  (:require [augur.calibrate :as cal]
            [augur.ledger :as ledger]
            [clojure.edn]
            [clojure.test :refer [deftest is testing]]))

(defn- close? [expected actual tol]
  (< (Math/abs (- (double expected) (double actual))) tol))

(def opts {:max-open 100 :max-rows 50 :max-keys 10 :forget 1.0 :calibration (assoc cal/defaults :forget 1.0)})

(def k [:gate :no-edits "glm"])

(defn- run
  "A ledger after forecasts [p outcome] under key k, each registered then resolved."
  [L pairs]
  (reduce (fn [L [i [p y]]]
            (-> L
                (ledger/register {:id [:f i] :key k :p p :at i :bench {:prior 0.5}})
                (ledger/resolve [:f i] y {:at (inc i)})))
          L (map-indexed vector pairs)))

(defn- run-with
  "A ledger after forecasts [p outcome bench] under key k, each registered
  with its benchmarks (nil for none) then resolved."
  [L triples]
  (reduce (fn [L [i [p y bench]]]
            (-> L
                (ledger/register (cond-> {:id [:f i] :key k :p p :at i}
                                  bench (assoc :bench bench)))
                (ledger/resolve [:f i] y {:at (inc i)})))
          L (map-indexed vector triples)))

(deftest forecasts-are-scored-against-their-benchmarks
  (let [L (run (ledger/empty opts) [[0.9 true] [0.8 true] [0.2 false] [0.3 true]])
        r (ledger/record L k)]
    (is (= 4.0 (:n r)))
    (is (close? (/ (+ 0.01 0.04 0.04 0.49) 4.0) (:brier r) 1e-12))
    (is (close? (/ (+ (Math/log 0.9) (Math/log 0.8) (Math/log 0.8) (Math/log 0.3)) 4.0) (:log r) 1e-12))
    (is (close? (- 1.0 (/ 0.58 1.0)) (get-in r [:skill :prior]) 1e-12) "Brier skill over always 0.5")
    (is (= 0 (:open r)))
    (is (= 4 (count (ledger/rows L k))))
    (is (= [:f 0] (:id (first (ledger/rows L k)))))))

(deftest skill-is-paired-with-its-benchmark
  (testing "a benchmark is scored only on the rows it forecast"
    (let [L (run-with (ledger/empty opts) [[0.9 true {:prior 0.5}] [0.9 false nil]])
          r (ledger/record L k)
          e (get-in L [:by-key k :bench :prior])]
      (is (= 2.0 (:n r)) "the key keeps both rows")
      (is (close? 1.0 (:n e) 1e-12) "the benchmark keeps one")
      (is (close? 0.25 (:brier e) 1e-12))
      (is (close? 0.01 (:model-brier e) 1e-12) "the model's sum covers that same row")
      (is (close? 0.96 (get-in r [:skill :prior]) 1e-12) "1 - 0.01/0.25 over the paired row")
      (is (not (close? -2.28 (get-in r [:skill :prior]) 1e-9)) "not the key's 0.82 over both rows")))
  (testing "a benchmark introduced once the key has rows pairs from its first row"
    (let [L (run-with (ledger/empty opts) [[0.9 true nil] [0.3 true {:late 0.6}]])
          r (ledger/record L k)
          e (get-in L [:by-key k :bench :late])]
      (is (= 2.0 (:n r)))
      (is (close? 1.0 (:n e) 1e-12))
      (is (close? 0.49 (:model-brier e) 1e-12))
      (is (close? 0.16 (:brier e) 1e-12))
      (is (close? -2.0625 (get-in r [:skill :late]) 1e-12) "1 - 0.49/0.16")
      (is (= #{:late} (set (keys (:skill r))))))))

(deftest skill-decays-on-the-benchmarks-own-clock
  (let [L (run-with (ledger/empty (assoc opts :forget 0.5))
                    [[0.8 true {:b 0.6}] [0.9 false nil] [0.7 true {:b 0.4}]])
        r (ledger/record L k)
        e (get-in L [:by-key k :bench :b])]
    (is (close? 1.75 (:n r) 1e-12) "the key decays at each of its three resolutions")
    (is (close? 1.5 (:n e) 1e-12) "the benchmark only at its two")
    (is (close? 0.44 (:brier e) 1e-12) "0.5*0.16 + 0.36")
    (is (close? 0.11 (:model-brier e) 1e-12) "0.5*0.04 + 0.09 on the same clock")
    (is (close? 0.75 (get-in r [:skill :b]) 1e-12) "1 - 0.11/0.44")
    (is (not (close? -0.14772727272727293 (get-in r [:skill :b]) 1e-9)) "not the key's 0.505 over all three")))

(deftest skill-needs-a-paired-model-sum
  (testing "a benchmark sum kept before :model-brier yields no skill"
    (let [L (-> (run-with (ledger/empty opts) [[0.9 true {:prior 0.5}]])
                (update-in [:by-key k :bench :prior] dissoc :model-brier))
          r (ledger/record L k)]
      (is (= {} (:skill r)) "no fallback to the key's sums")
      (is (close? 0.01 (:brier r) 1e-12) "the key's own score is untouched")))
  (testing "nor do later rows, which cannot pair with the old sum"
    (let [L (-> (run-with (ledger/empty opts) [[0.9 true {:prior 0.5}]])
                (update-in [:by-key k :bench :prior] dissoc :model-brier)
                (run-with [[0.3 true {:prior 0.5}]]))
          r (ledger/record L k)
          e (get-in L [:by-key k :bench :prior])]
      (is (= {} (:skill r)))
      (is (close? 2.0 (:n e) 1e-12) "the benchmark's own sum still grows")
      (is (close? 0.5 (:brier e) 1e-12))
      (is (not (contains? e :model-brier)) "no model sum over just the new row"))))

(deftest folded-keys-keep-their-benchmark-pairs
  (let [fold (fn [L [i key p bench]]
               (-> L
                   (ledger/register (cond-> {:id [:f i] :key key :p p :at i}
                                      bench (assoc :bench bench)))
                   (ledger/resolve [:f i] true {:at (inc i)})))
        one-key (assoc opts :max-keys 1)
        other-b (fn [L] (get-in L [:by-key ::ledger/other :bench :b]))]
    (testing "both sides paired: the sums add"
      (let [L (reduce fold (ledger/empty one-key) [[0 :a 0.9 {:b 0.5}] [1 :b 0.3 {:b 0.5}] [2 :c 0.5 nil]])
            r (ledger/record L ::ledger/other)
            e (other-b L)]
        (is (= 2 (:dropped-keys (ledger/stats L))))
        (is (close? 2.0 (:n r) 1e-12))
        (is (close? 2.0 (:n e) 1e-12))
        (is (close? 0.5 (:brier e) 1e-12))
        (is (close? 0.5 (:model-brier e) 1e-12))
        (is (close? 0.0 (get-in r [:skill :b]) 1e-12) "1 - 0.5/0.5")))
    (testing "one side unpaired (a sum kept before :model-brier): no skill, no half pair"
      (let [L (-> (ledger/empty one-key)
                  (fold [0 :a 0.9 {:b 0.5}])
                  (update-in [:by-key :a :bench :b] dissoc :model-brier)
                  (fold [1 :b 0.3 {:b 0.5}])
                  (fold [2 :c 0.5 nil]))
            r (ledger/record L ::ledger/other)
            e (other-b L)]
        (is (close? 2.0 (:n e) 1e-12))
        (is (close? 0.5 (:brier e) 1e-12))
        (is (not (contains? e :model-brier)) "not just the new key's 0.49 over two rows")
        (is (= {} (:skill r)))))))

(deftest recalibration-learns-the-keys-record
  (let [L (run (ledger/empty opts) (for [i (range 200)] [0.9 (even? i)]))]
    (is (< 0.45 (ledger/calibrated L k 0.9) 0.55) "overconfident forecasts pulled in")
    (is (= 0.3 (ledger/calibrated L [:other-key] 0.3)) "a key with no record passes through")
    (is (some (fn [[_ rate n]] (and (close? 0.5 rate 1e-9) (= 200.0 n))) (:reliability (ledger/record L k))))))

(deftest ids-and-unknowns
  (let [L (ledger/register (ledger/empty opts) {:id 1 :key k :p 0.5 :at 0})]
    (is (thrown? Exception (ledger/register L {:id 1 :key k :p 0.4 :at 1})) "an open id is not overwritten")
    (is (= 1 (:unknown (ledger/stats (ledger/resolve L 99 true {:at 1})))) "an unknown id is counted")
    (is (= 1 (:open (ledger/stats (ledger/resolve L 99 true {:at 1})))))
    (is (thrown? Exception (ledger/register nil {:id 2 :key k :p 0.5 :at 0})))))

(deftest expired-forecasts-are-never-scored
  (let [L (-> (ledger/empty opts)
              (ledger/register {:id 1 :key k :p 0.9 :at 0 :run "a"})
              (ledger/register {:id 2 :key k :p 0.9 :at 0 :run "b"})
              (ledger/expire #(= 1 (:id %)) {:at 5}))
        r (ledger/record L k)]
    (is (= 1 (:expired r)))
    (is (= 1 (:open r)))
    (is (= 0.0 (:n r)))
    (is (nil? (:brier r)))))

(deftest state-is-bounded
  (testing "open forecasts beyond :max-open expire oldest first"
    (let [L (reduce #(ledger/register %1 {:id %2 :key k :p 0.5 :at %2}) (ledger/empty (assoc opts :max-open 3)) (range 5))]
      (is (= #{2 3 4} (set (keys (:open L)))))
      (is (= 2 (:expired (ledger/record L k))))))
  (testing "rows beyond :max-rows are dropped, their scores kept"
    (let [L (run (ledger/empty (assoc opts :max-rows 3)) (repeat 10 [0.5 true]))]
      (is (= 3 (count (ledger/rows L k))))
      (is (= 10.0 (:n (ledger/record L k))))))
  (testing "keys beyond :max-keys fold into ::other"
    (let [L (reduce (fn [L i] (-> L (ledger/register {:id i :key [:k i] :p 0.5 :at i}) (ledger/resolve i true {:at i})))
                    (ledger/empty (assoc opts :max-keys 3)) (range 5))]
      (is (= 4 (count (ledger/keys L))) "three keys and ::other")
      (is (= 2.0 (:n (ledger/record L ::ledger/other))))
      (is (= #{[:k 2] [:k 3] [:k 4]} (set (remove #{::ledger/other} (ledger/keys L)))) "the least recent go"))))

(deftest forgetting-weighs-recent-forecasts-more
  (let [L (run (ledger/empty (assoc opts :forget 0.5)) [[0.9 false] [0.9 true]])]
    (is (close? 1.5 (:n (ledger/record L k)) 1e-12))
    (is (close? (/ (+ (* 0.5 0.81) 0.01) 1.5) (:brier (ledger/record L k)) 1e-12))))

(deftest state-is-edn
  (let [L (-> (run (ledger/empty opts) [[0.9 true] [0.2 false]])
              (ledger/register {:id "open" :key [:judge :pass] :p 0.7 :at 3 :x {:turns 12}}))]
    (is (= L (clojure.edn/read-string (pr-str L))))
    (is (= {:n 0.0 :brier nil :log nil :skill {} :reliability [] :open 0 :expired 0} (ledger/record nil k))
        "nil reads as an empty ledger")))

(deftest the-ledger-bounds-its-own-calibration-call
  ;; each resolution is learned as a batch of one under one key, so the
  ;; ledger supplies that call's :max-keys itself: :calibration carries none,
  ;; and a stray one there is not what bounds the ledger's table
  (let [calibrated (fn [calibration]
                     (-> (run (ledger/empty (assoc opts :calibration calibration)) [[0.9 true] [0.9 false]])
                         (ledger/calibrated k 0.9)))]
    (is (not (contains? (:calibration opts) :max-keys)) "the ledger's callers never gave a cap")
    (is (close? (/ 10.0 12.0) (calibrated (assoc cal/defaults :forget 1.0)) 1e-12)
        "one hit of two at 0.9, shrunk by 10: (1 + 10 x 0.9) / (2 + 10)")
    (is (close? (/ 10.0 12.0) (calibrated (assoc cal/defaults :forget 1.0 :max-keys 0)) 1e-12)
        "a cap in :calibration is not the one the ledger learns under")))
