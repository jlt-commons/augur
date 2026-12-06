(ns augur.logit
  "Weighted Bayesian logistic regression: Gaussian priors centred on zero
  (ridge) or on given means on standardized inputs, or a horseshoe-like
  reweighting of them, fit by damped Newton steps, with a free intercept or
  none. Rows are {:x :y :w :o}: x the inputs (x[0]
  the intercept's 1) as a double array or a vector, y a boolean, w a
  weight, and o an optional offset, a fixed part of the log odds (another
  model's contribution, say; 0 when absent).

  Fitting is for the end of a run or offline: it is O(rows x inputs^2) per
  step. `fit` returns a double array; `->state` makes it a vector of
  numbers for storing as EDN, and `predict` takes either.

  Options: :prior, the prior precision on the standardized scale, is
  required; :iterations (25) bounds the Newton steps; :start gives
  coefficients to start from."
  (:require [augur.math :as m]))

(set! *unchecked-math* true)

(defn- ->array ^doubles [x]
  (if (vector? x) (double-array x) x))

(defn ->state
  "Coefficients as plain data: a vector of doubles."
  [beta]
  (mapv double beta))

(defn <-state
  "Coefficients from their plain data, as `fit` returns them."
  ^doubles [state]
  (double-array state))

(defn- softplus ^double [^double e]
  (if (> e 0.0) (+ e (Math/log1p (Math/exp (- e)))) (Math/log1p (Math/exp e))))

(defn fit
  "Coefficients for `rows` ({:x double[k] :y bool :w weight}), x[0] the
  intercept, which is left free; the others have prior precision :prior on
  the scale of their standard deviation in the rows, so the prior does not
  depend on units. Damped Newton steps, each halved until the penalized
  likelihood improves, until they are small or :iterations (default 25) have
  run. :start gives coefficients to start from; :penalties, one multiplier
  of :prior per coefficient (`fit-shrunk`); :raw, a set of coefficient
  indices whose prior precision is on the input's own scale instead, as for
  an indicator: standardized, a pattern on in a handful of rows has a tiny
  spread, so a weak prior, and those rows alone set its coefficient; on its
  own scale the prior holds it near zero until outcomes accumulate.
  :intercept false fits without one: x has no constant, every coefficient
  has the prior, and the inputs are scaled but not centred, so a level in
  the outcomes cannot be absorbed (bnm-z62). :prior-mean, one value per
  coefficient on the inputs' own scale (the intercept's ignored), centres
  the Gaussian priors there instead of at 0."
  ^doubles [rows ^long k {:keys [prior start iterations penalties raw intercept prior-mean] :or {iterations 25 intercept true}}]
  (when-not prior (throw (ex-info "augur.logit/fit needs :prior" {})))
  (let [start (some-> start ->array)
        ;; the first coefficient with a prior: 1 past an intercept, else 0
        s0 (if intercept 1 0)
        rows (vec rows)
        n (count rows)
        prior (double prior)
        ;; the standardized inputs, row-major in one array
        ^doubles z (double-array (* n k))
        ^doubles ys (double-array n)
        ^doubles ws (double-array n)
        ^doubles os (double-array n)
        ^doubles mean (double-array k) ^doubles sd (double-array k 1.0)
        _ (dotimes [r n]
            (let [{:keys [x y w o]} (rows r) ^doubles x (->array x)]
              (System/arraycopy x 0 z (* r k) k)
              (aset os r (double (or o 0.0)))
              (aset ys r (if y 1.0 0.0))
              (aset ws r (double w))))
        wsum (Math/max 1e-12 (loop [r 0 acc 0.0] (if (< r n) (recur (inc r) (+ acc (aget ws r))) acc)))
        _ (dotimes [r n]
            (let [w (aget ws r) o (* r k)]
              (dotimes [j k] (aset mean j (+ (aget mean j) (* w (aget z (+ o j))))))))
        _ (dotimes [j k] (aset mean j (if intercept (/ (aget mean j) wsum) 0.0)))
        _ (let [^doubles v (double-array k)]
            (dotimes [r n]
              (let [w (aget ws r) o (* r k)]
                (dotimes [j k] (let [d (- (aget z (+ o j)) (aget mean j))] (aset v j (+ (aget v j) (* w d d)))))))
            (dotimes [j k]
              (let [s (Math/sqrt (/ (aget v j) wsum))]
                (aset sd j (if (> s 1e-9) s 1.0)))))
        _ (when intercept (aset mean 0 0.0) (aset sd 0 1.0))
        _ (dotimes [r n]
            (let [o (* r k)]
              (when intercept (aset z o 1.0))
              (loop [j s0] (when (< j k) (aset z (+ o j) (/ (- (aget z (+ o j)) (aget mean j)) (aget sd j))) (recur (inc j))))))
        ;; the start, on the standardized scale
        ^doubles b (double-array k)
        _ (when start
            (let [^doubles st start]
              (when intercept
                (aset b 0 (+ (aget st 0) (loop [j 1 acc 0.0] (if (< j k) (recur (inc j) (+ acc (* (aget st j) (aget mean j)))) acc)))))
              (loop [j s0] (when (< j k) (aset b j (* (aget st j) (aget sd j))) (recur (inc j))))))
        ;; :penalties scales each coefficient's precision (on the
        ;; standardized scale); the intercept stays nearly free
        ^doubles pen (double-array (if penalties (map #(* prior (double %)) penalties) (repeat k prior)))
        ;; b = beta * sd, so a precision P on beta is P / sd^2 on b
        _ (doseq [j raw :when (<= s0 (long j) (dec k))]
            (aset pen (long j) (/ (aget pen (long j)) (let [s (aget sd (long j))] (* s s)))))
        _ (when intercept (aset pen 0 1e-4))
        ;; the prior means, on the standardized scale (b = beta * sd)
        ^doubles mb (double-array k)
        _ (when prior-mean
            (loop [j s0] (when (< j k) (aset mb j (* (double (nth prior-mean j)) (aget sd j))) (recur (inc j)))))
        eta (fn ^double [^doubles bb ^long r]
              (let [o (* r k)]
                (loop [i 0 acc (aget os r)] (if (< i k) (recur (inc i) (+ acc (* (aget bb i) (aget z (+ o i))))) acc))))
        objective (fn ^double [^doubles bb]
                    (- (loop [r 0 acc 0.0]
                         (if (< r n)
                           (let [e (eta bb r)]
                             (recur (inc r) (+ acc (* (aget ws r) (- (* (aget ys r) e) (softplus e))))))
                           acc))
                       (* 0.5 (loop [j 0 acc 0.0] (if (< j k) (recur (inc j) (+ acc (let [d (- (aget bb j) (aget mb j))] (* (aget pen j) d d)))) acc)))))]
    (loop [it 0 obj (objective b)]
      (when (< it iterations)
        (let [^doubles h (double-array (* k k))
              ^doubles g (double-array k)]
          (dotimes [r n]
            (let [o (* r k)
                  p (m/expit (eta b r))
                  w (aget ws r)
                  rr (* w (- (aget ys r) p))
                  s (* w (Math/max 1e-9 (* p (- 1.0 p))))]
              (dotimes [i k]
                (let [sxi (* s (aget z (+ o i)))
                      hi (* i k)]
                  (aset g i (+ (aget g i) (* rr (aget z (+ o i)))))
                  ;; upper triangle only
                  (loop [j i]
                    (when (< j k)
                      (aset h (+ hi j) (+ (aget h (+ hi j)) (* sxi (aget z (+ o j)))))
                      (recur (inc j))))))))
          (dotimes [i k]
            (loop [j (inc i)] (when (< j k) (aset h (+ (* j k) i) (aget h (+ (* i k) j))) (recur (inc j))))
            (aset g i (- (aget g i) (* (aget pen i) (- (aget b i) (aget mb i)))))
            (aset h (+ (* i k) i) (+ (aget h (+ (* i k) i)) (aget pen i))))
          (let [^doubles step (m/solve-spd h g k)
                ;; halve the step until the objective improves
                [nb nobj] (loop [t 1.0 tries 0]
                            (let [^doubles cand (double-array k)]
                              (dotimes [i k] (aset cand i (+ (aget b i) (* t (aget step i)))))
                              (let [o (objective cand)]
                                (if (or (> o obj) (>= tries 30))
                                  [cand o]
                                  (recur (* 0.5 t) (inc tries))))))
                moved (loop [i 0 acc 0.0] (if (< i k) (recur (inc i) (Math/max acc (Math/abs (- (aget ^doubles nb i) (aget b i))))) acc))]
            (when (> nobj obj)
              (System/arraycopy nb 0 b 0 k))
            (when (and (> nobj obj) (> moved 1e-6))
              (recur (inc it) (Math/max obj nobj)))))))
    ;; back to the inputs' own scale
    (let [^doubles beta (double-array k)]
      (loop [j s0] (when (< j k) (aset beta j (/ (aget b j) (aget sd j))) (recur (inc j))))
      (when intercept
        (aset beta 0 (- (aget b 0) (loop [j 1 acc 0.0] (if (< j k) (recur (inc j) (+ acc (* (aget beta j) (aget mean j)))) acc)))))
      beta)))

(defn fit-shrunk
  "`fit` with a horseshoe-like penalty in place of the ridge: the log
  penalty log(b^2 + c), majorized by a ridge reweighted each round (Candes,
  Wakin & Boyd 2008), each coefficient's precision scaled by
  10c / (b^2 + c) with c the ridge's prior variance on the standardized
  scale: ten times the ridge's shrinkage near zero, the ridge's own at
  b^2 = 9c, less beyond, so small coefficients are shrunk harder and large
  ones freed, as the
  horseshoe does for many weak signals among a few strong ones (Carvalho,
  Polson & Scott 2010). `rounds` reweightings (3)."
  ^doubles [rows ^long k {:keys [prior rounds] :or {rounds 3} :as opts}]
  (when-not prior (throw (ex-info "augur.logit/fit-shrunk needs :prior" {})))
  (let [rows (vec rows)
        n (count rows)
        ;; each input's weighted spread in the rows, as `fit` standardizes,
        ;; to read coefficients on the scale the penalties act on
        wsum (max 1e-12 (reduce + (map #(double (:w %)) rows)))
        sd (vec (for [j (range k)]
                  (let [mu (/ (reduce + (map #(* (double (:w %)) (aget (->array (:x %)) j)) rows)) wsum)
                        s (Math/sqrt (/ (reduce + (map #(let [d (- (aget (->array (:x %)) j) mu)] (* (double (:w %)) d d)) rows))
                                        wsum))]
                    (if (> s 1e-9) s 1.0))))
        c (/ 1.0 (double prior))]
    (loop [r 0 beta (fit rows k opts)]
      (if (>= r rounds)
        beta
        (let [mult (vec (for [j (range k)]
                          (if (zero? j) 1.0 (let [b (* (aget ^doubles beta j) (sd j))] (/ (* 10.0 c) (+ (* b b) c))))))]
          (recur (inc r) (fit rows k (assoc opts :penalties mult :start beta))))))))

(defn predict
  "The probability for inputs x (x[0] the intercept's 1) under
  coefficients beta: arrays, or vectors as `->state` gives; `offset` is
  added to the log odds."
  (^double [beta x] (predict beta x 0.0))
  (^double [beta x offset]
   (let [^doubles beta (->array beta) ^doubles x (->array x)]
     (m/expit (loop [i 0 acc (double offset)] (if (< i (alength beta)) (recur (inc i) (+ acc (* (aget beta i) (aget x i)))) acc))))))

(defn- posterior-variances
  "The standardized coefficients of `beta` and the diagonal of their
  posterior covariance (the inverse of the penalized Hessian at beta), on
  the scale `fit` standardizes to: [b v], each a double array of k."
  [rows ^long k ^doubles beta ^double prior]
  (let [rows (vec rows)
        n (count rows)
        xs (mapv #(->array (:x %)) rows)
        ws (mapv #(double (:w %)) rows)
        wsum (Math/max 1e-12 (double (reduce + ws)))
        mean (double-array k) sd (double-array k 1.0)]
    (dotimes [r n] (let [^doubles x (xs r) w (double (ws r))] (dotimes [j k] (aset mean j (+ (aget mean j) (* w (aget x j)))))))
    (dotimes [j k] (aset mean j (/ (aget mean j) wsum)))
    (let [v (double-array k)]
      (dotimes [r n] (let [^doubles x (xs r) w (double (ws r))] (dotimes [j k] (let [d (- (aget x j) (aget mean j))] (aset v j (+ (aget v j) (* w d d)))))))
      (dotimes [j k] (let [s (Math/sqrt (/ (aget v j) wsum))] (aset sd j (if (> s 1e-9) s 1.0)))))
    (aset mean 0 0.0) (aset sd 0 1.0)
    (let [h (double-array (* k k))
          z (double-array k)]
      (dotimes [r n]
        (let [^doubles x (xs r)
              e (loop [i 0 acc (double (or (:o (rows r)) 0.0))] (if (< i k) (recur (inc i) (+ acc (* (aget beta i) (aget x i)))) acc))
              p (m/expit e)
              s (* (double (ws r)) (Math/max 1e-9 (* p (- 1.0 p))))]
          (aset z 0 1.0)
          (loop [j 1] (when (< j k) (aset z j (/ (- (aget x j) (aget mean j)) (aget sd j))) (recur (inc j))))
          ;; upper triangle only, mirrored below
          (dotimes [i k] (let [si (* s (aget z i)) hi (* i k)]
                           (loop [j i] (when (< j k) (aset h (+ hi j) (+ (aget h (+ hi j)) (* si (aget z j)))) (recur (inc j))))))))
      (dotimes [i k] (loop [j (inc i)] (when (< j k) (aset h (+ (* j k) i) (aget h (+ (* i k) j))) (recur (inc j)))))
      (aset h 0 (+ (aget h 0) 1e-4))
      (loop [j 1] (when (< j k) (aset h (+ (* j k) j) (+ (aget h (+ (* j k) j)) prior)) (recur (inc j))))
      (let [b (double-array k) v (double-array k)]
        (dotimes [j k] (aset b j (* (aget beta j) (aget sd j))))
        (dotimes [j k]
          (let [e (double-array k)]
            (aset e j 1.0)
            (aset v j (aget ^doubles (m/solve-spd h e k) j))))
        [b v]))))

(defn evidence-step
  "The ridge precision after one evidence step from coefficients `beta`
  fit to `rows` at precision `prior`. MacKay's (1992) update gamma /
  sum(b^2), gamma = (k-1) - prior * sum(v) the coefficients' effective
  number, b the standardized coefficients past the intercept and v their
  posterior variances: it has the fixed point of the Laplace EM step
  (k-1) / sum(b^2 + v) and gets there in far fewer steps, and the EM
  step is the fallback where it is undefined."
  ^double [rows ^long k ^doubles beta ^double prior]
  (let [[^doubles b ^doubles v] (posterior-variances rows k beta prior)
        bb (loop [j 1 acc 0.0] (if (< j k) (recur (inc j) (+ acc (* (aget b j) (aget b j)))) acc))
        vv (loop [j 1 acc 0.0] (if (< j k) (recur (inc j) (+ acc (aget v j))) acc))
        gamma (- (double (dec k)) (* prior vv))]
    (if (and (> gamma 0.0) (> bb 1e-12))
      (/ gamma bb)
      (/ (double (dec k)) (Math/max 1e-12 (+ bb vv))))))

(defn fit-evidence
  "`fit` with the prior precision estimated from the data rather than
  given: the coefficients past the intercept are a Gaussian random effect,
  and each of :rounds rounds fits at the current precision and takes an
  `evidence-step` from it (MacKay 1992; Wood 2011). This
  is what lets the ridge be estimated beside random effects that compete
  with it for the same signal. :prior is the starting precision; :rounds
  is required. {:beta :prior}."
  [rows ^long k {:keys [prior rounds start iterations]}]
  (when-not (and prior rounds) (throw (ex-info "augur.logit/fit-evidence needs :prior and :rounds" {})))
  (let [rows (vec rows)]
    (loop [r 0 prior (double prior) beta start]
      (let [beta (fit rows k (cond-> {:prior prior :start beta} iterations (assoc :iterations iterations)))]
        (if (>= r rounds)
          {:beta beta :prior prior}
          (let [prior' (evidence-step rows k beta prior)]
            (if (< (Math/abs (- (Math/log prior') (Math/log prior))) 1e-4)
              {:beta (fit rows k (cond-> {:prior prior' :start beta} iterations (assoc :iterations iterations))) :prior prior'}
              (recur (inc r) prior' beta))))))))
