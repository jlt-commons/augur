(ns augur.calibrate
  "Turning raw probabilities into calibrated ones, learned from how past
  forecasts turned out.

  Online: raw probabilities are binned per key (any value), and each bin
  keeps forgetting-weighted counts of how often the outcome followed. The
  calibrated probability is a Beta posterior mean, the bin's observed rate
  shrunk toward the raw probability when the bin has seen little, made
  nondecreasing across bins. The table is plain EDN.

  In bulk, from past forecasts and outcomes: the isotonic fit (CORP) or a
  logistic fit on the logit (Cox 1958), each as a function of a new
  forecast.

  The options, every one required by the functions that use it:
    :edges     upper edges of the probability bins, ascending, the last 1.0
    :shrink    pseudo-observations at the raw probability each bin starts with
    :forget    the discount applied to old counts each time a batch is learned
    :max-keys  the keys `learn` may hold in a table, a positive integer: a
               batch whose new keys would take it past that is refused
    :prior     what a bin is shrunk toward (calibrate): :raw, the default,
               or :neighbour; and :populated, the forecasts a bin needs to
               lend its calibration under :neighbour (default :shrink)
    :bin-prior the raw probability each bin stands for (calibrate): :query,
               the default, or :center, which is monotone at the edges")

(def defaults
  "The values bayesian-news-model uses: for reference, not applied."
  {:edges [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 1.0]
   :shrink 10.0
   :forget 0.9})

(defn- bin-of [edges p]
  (or (first (keep-indexed (fn [i e] (when (<= p e) i)) edges))
      (dec (count edges))))

(defn isotonic
  "The weighted least-squares nondecreasing fit to ys: pool adjacent
  violators, in one pass with backtracking (a port of scikit-learn's
  _inplace_contiguous_isotonic_regression). The CORP reliability diagram
  (Dimitriadis, Gneiting & Jordan 2021) is this fit of outcomes on forecasts."
  [ys ws]
  (let [n (count ys)
        y (double-array ys) w (double-array ws)
        target (long-array (range n))]
    (loop [i 0]
      (when (< i n)
        (let [k (inc (aget target i))]
          (when (< k n)
            (if (< (aget y i) (aget y k))
              (recur k)
              (let [i' (loop [k k swy (* (aget w i) (aget y i)) sw (aget w i)]
                         (let [prev (aget y k)
                               swy (+ swy (* (aget w k) (aget y k)))
                               sw (+ sw (aget w k))
                               k (inc (aget target k))]
                           (if (or (= k n) (< prev (aget y k)))
                             (do (aset y i (/ swy sw))
                                 (aset w i sw)
                                 (aset target i (dec k))
                                 (aset target (dec k) i)
                                 (if (pos? i) (aget target (dec i)) i))
                             (recur k swy sw))))]
                (recur i')))))))
    (loop [i 0]
      (when (< i n)
        (let [k (inc (aget target i))]
          (doseq [j (range (inc i) k)] (aset y j (aget y i)))
          (recur k))))
    (vec y)))

(defn- bin-center [edges i]
  (let [lo (if (zero? i) 0.0 (nth edges (dec i)))]
    (/ (+ lo (nth edges i)) 2.0)))

(defn- neighbour-ratios
  "Each bin's ratio of observed rate to raw probability, borrowed from the
  nearest bin that has seen at least `populated` (the nearer below on a
  tie) when it has seen less itself; nil when no bin has."
  [edges pos n populated]
  (let [k (count edges)
        own (vec (for [i (range k)]
                   (when (>= (nth n i) populated)
                     (/ (/ (nth pos i) (nth n i)) (bin-center edges i)))))
        seen (keep-indexed (fn [i r] (when r i)) own)]
    (when (seq seen)
      (vec (for [i (range k)]
             (or (nth own i)
                 (nth own (apply min-key #(+ (* 2 (Math/abs (long (- % i)))) (if (< % i) 0 1)) seen))))))))

(defn calibrate
  "The calibrated probability for raw `p` under key `k` of table `cal`: each
  bin's observed rate shrunk toward a prior (`p` itself for p's bin), then
  made nondecreasing across bins by pooling adjacent violators, so a higher
  forecast is never calibrated lower. `p` itself for a key not in the
  table.

  The prior is :prior in the options. :raw, the default, is the raw
  probability. :neighbour is the raw probability scaled by how the nearest
  bin that has seen at least :populated forecasts (default :shrink) came
  true against its own, for a bin that has seen fewer: a raw probability
  the key rarely gives then borrows the calibration of those it often
  gives, not the raw value's. With no such bin it is the raw probability.

  The raw probability a bin stands for is :bin-prior. :query, the default,
  takes `p` itself for p's bin and the centre for the others, so the map
  moves with the query and can fall at a bin's edge. :center takes every
  bin's centre, p's too: one map for every query, nondecreasing over the
  whole range, constant within a bin."
  [cal k p {:keys [edges shrink prior populated bin-prior] :or {prior :raw bin-prior :query}}]
  (if-let [{:keys [pos n]} (get cal k)]
    (let [b (bin-of edges p)
          raw (fn [i] (if (and (= i b) (not= bin-prior :center)) p (bin-center edges i)))
          ratios (when (= prior :neighbour) (neighbour-ratios edges pos n (or populated shrink)))
          thin? (fn [i] (< (nth n i) (or populated shrink)))
          target (fn [i] (if (and ratios (thin? i)) (min 1.0 (* (raw i) (nth ratios i))) (raw i)))
          est (mapv (fn [i] (/ (+ (nth pos i) (* shrink (target i))) (+ (nth n i) shrink))) (range (count edges)))
          ws (mapv #(+ % shrink) n)]
      (nth (isotonic est ws) b))
    p))

(defn learn
  "Table `cal` (nil for none) updated with a batch of resolved forecasts
  {:key :p :outcome}: the old counts discounted by :forget once, then the
  batch added. The table holds at most :max-keys keys: a batch whose new
  keys would take it past that throws before anything is changed, so no
  key's history is folded away. Only the batch's keys are read before they
  are counted, so the check costs no more than the keys."
  [cal outcomes {:keys [edges forget max-keys]}]
  (when-not (and (int? max-keys) (pos? max-keys))
    (throw (ex-info (str "augur.calibrate/learn needs a positive integer :max-keys, the keys the table may hold; got " (pr-str max-keys))
                    {:max-keys max-keys})))
  (let [new-keys (remove #(contains? cal %) (distinct (map :key outcomes)))
        total (+ (count cal) (count new-keys))]
    (when (> total max-keys)
      (throw (ex-info (str "augur.calibrate/learn: " total " keys would exceed :max-keys " max-keys
                           (when (seq new-keys) (str "; new " (pr-str (vec new-keys)))))
                      {:max-keys max-keys :keys total})))
    (let [nb (count edges)
          empty-bins {:pos (vec (repeat nb 0.0)) :n (vec (repeat nb 0.0))}
          decayed (into {} (for [[k b] cal]
                             [k {:pos (mapv #(* forget %) (:pos b))
                                 :n (mapv #(* forget %) (:n b))}]))]
      (reduce (fn [cal {:keys [key p outcome]}]
                (let [i (bin-of edges p)]
                  (-> cal
                      (update key #(or % empty-bins))
                      (update-in [key :n i] + 1.0)
                      (update-in [key :pos i] + (if outcome 1.0 0.0)))))
              decayed outcomes))))

(defn isotonic-map
  "Recalibration learned from past forecasts ps and their outcomes ys: the
  isotonic fit of outcome on forecast (CORP), as a step function of a new
  forecast (the step at or below it; the lowest step below the range).
  Forecasts that are the same are one observation of their outcomes' mean,
  weighted by how many they are, so the fit does not depend on the order
  the tied rows came in."
  [ps ys]
  (let [groups (->> (map vector ps ys)
                    (group-by #(double (first %)))
                    (sort-by key)
                    (map (fn [[p g]] [p (count g) (/ (count (filter second g)) (double (count g)))])))
        xs (double-array (map first groups))
        fit (double-array (isotonic (map #(nth % 2) groups) (map second groups)))
        n (alength xs)]
    (fn [p]
      ;; the last index with x <= p, by bisection
      (let [j (loop [lo -1 hi n]
                (if (<= (- hi lo) 1)
                  lo
                  (let [mid (quot (+ lo hi) 2)]
                    (if (<= (aget xs mid) p) (recur mid hi) (recur lo mid)))))]
        (aget fit (max 0 (min (dec n) j)))))))

(defn logistic-map
  "Recalibration learned from past forecasts ps and outcomes ys: a logistic
  regression of the outcome on the forecast's logit (Cox 1958), so a
  forecast too extreme is pulled in by a slope below one. Strictly
  monotone, so it keeps the forecasts' order, where the isotonic fit's
  flat steps tie them."
  [ps ys]
  (let [logit (fn [p] (let [p (min (max p 1e-6) (- 1.0 1e-6))] (Math/log (/ p (- 1.0 p)))))
        ;; Newton's method on two parameters, from the identity map
        rows (map (fn [p y] [(logit p) (if y 1.0 0.0)]) ps ys)]
    (loop [a 0.0 b 1.0 it 0]
      (let [[ga gb haa hab hbb]
            (reduce (fn [[ga gb haa hab hbb] [x y]]
                      (let [q (/ 1.0 (+ 1.0 (Math/exp (- (+ a (* b x))))))
                            r (- y q) v (* q (- 1.0 q))]
                        [(+ ga r) (+ gb (* r x)) (+ haa v) (+ hab (* v x)) (+ hbb (* v x x))]))
                    [0.0 0.0 1e-6 0.0 1e-6] rows)
            det (- (* haa hbb) (* hab hab))
            da (/ (- (* hbb ga) (* hab gb)) det)
            db (/ (- (* haa gb) (* hab ga)) det)]
        (if (or (>= it 50) (< (+ (Math/abs da) (Math/abs db)) 1e-9))
          (fn [p] (/ 1.0 (+ 1.0 (Math/exp (- (+ a (* b (logit p))))))))
          (recur (+ a da) (+ b db) (inc it)))))))
