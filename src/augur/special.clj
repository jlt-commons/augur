(ns augur.special
  "Special functions, held to scipy in the tests: the regularized incomplete
  gamma and beta functions and their uses (the chi-square tail, the normal
  cdf to double precision, Student's t cdf), the inverse incomplete beta,
  and the normal quantile refined to full precision."
  (:require [augur.math :as m]))

(defn log-gamma
  "ln Γ(x) (`augur.math/log-gamma`)."
  ^double [^double x]
  (m/log-gamma x))

(defn log-beta
  "ln B(a, b)."
  ^double [^double a ^double b]
  (m/log-beta a b))

(def ^:private max-terms
  "The most terms any series or continued fraction here may take before it
  is declared unconverged: a fraction of a second, enough for shapes up to
  about 6e13 (the beta fraction near its mean) or 3e10 (the gamma series)."
  2000000)

(defn- unconverged
  "The ex-info a series or fraction throws when it has not converged within
  `terms`: its partial value is not the function, and returning it silently
  read I_1/2(1e8, 1e8) as 0.50013."
  [what terms data]
  (ex-info (str "augur.special/" what ": did not converge within " terms " terms")
           (assoc data :terms terms)))

(defn- gamma-series-terms
  "The terms P's series may take: its terms x^n / (a+1)...(a+n) fall like
  e^(-n^2 / 2a) where x is near a, the slowest case, so 1e-16 is reached by
  n = 8.6 sqrt(a); 1000 at least, as before."
  ^long [^double a]
  (long (min max-terms (+ 1000.0 (* 12.0 (Math/sqrt a))))))

(defn- gamma-series
  "P(a, x) by its series, for x < a + 1. Throws once it has taken
  `gamma-series-terms` without converging."
  ^double [^double a ^double x]
  (let [cap (gamma-series-terms a)]
    (loop [n 1 term (/ 1.0 a) sum (/ 1.0 a)]
      (cond
        (< (Math/abs term) (* (Math/abs sum) 1e-16))
        (* sum (Math/exp (- (* a (Math/log x)) x (m/log-gamma a))))
        (> n cap) (throw (unconverged "gamma-p" cap {:a a :x x}))
        :else (let [term (* term (/ x (+ a n)))] (recur (inc n) term (+ sum term)))))))

(defn- gamma-cf
  "Q(a, x) by Lentz's continued fraction, for x >= a + 1. Throws once it
  has taken `gamma-series-terms` without converging."
  ^double [^double a ^double x]
  (let [tiny 1e-300 cap (gamma-series-terms a)]
    (loop [i 1 b (+ x 1.0 (- a)) c (/ 1.0 tiny) d (/ 1.0 (+ x 1.0 (- a))) h (/ 1.0 (+ x 1.0 (- a)))]
      (let [an (* (- i) (- i a))
            b (+ b 2.0)
            d (let [d (+ (* an d) b)] (/ 1.0 (if (< (Math/abs d) tiny) tiny d)))
            c (let [c (+ b (/ an c))] (if (< (Math/abs c) tiny) tiny c))
            del (* d c)
            h (* h del)]
        (cond
          (< (Math/abs (- del 1.0)) 1e-16) (* h (Math/exp (- (* a (Math/log x)) x (m/log-gamma a))))
          (> i cap) (throw (unconverged "gamma-q" cap {:a a :x x}))
          :else (recur (inc i) b c d h))))))

(defn gamma-p
  "The regularized lower incomplete gamma P(a, x): its series below a + 1,
  else one less the continued fraction for Q (Numerical Recipes 6.2)."
  ^double [^double a ^double x]
  (cond
    (<= x 0.0) 0.0
    (< x (+ a 1.0)) (gamma-series a x)
    :else (- 1.0 (gamma-cf a x))))

(defn gamma-q
  "The regularized upper incomplete gamma Q(a, x) = 1 - P(a, x), computed
  directly in the upper tail, where 1 - P would cancel."
  ^double [^double a ^double x]
  (cond
    (<= x 0.0) 1.0
    (< x (+ a 1.0)) (- 1.0 (gamma-series a x))
    :else (gamma-cf a x)))

(defn chi2-sf
  "P(X > x) for a chi-square with k degrees of freedom."
  ^double [^double x ^long k]
  (gamma-q (/ k 2.0) (/ x 2.0)))

(defn phi
  "The standard normal cdf, exact to double precision: through the
  incomplete gamma, Φ(x) = (1 ± P(1/2, x²/2)) / 2. The limits at ±∞ are
  returned before the incomplete gamma, whose infinite argument is NaN;
  a NaN argument stays NaN."
  ^double [^double x]
  (cond
    (Double/isNaN x) Double/NaN
    (Double/isInfinite x) (if (pos? x) 1.0 0.0)
    :else (let [p (gamma-p 0.5 (/ (* x x) 2.0))]
            (if (neg? x) (* 0.5 (- 1.0 p)) (* 0.5 (+ 1.0 p))))))

(defn phi-sf
  "1 - Φ(x), without cancellation in the upper tail. The limits at ±∞ are
  returned first (1 at -∞, 0 at +∞); a NaN argument stays NaN."
  ^double [^double x]
  (cond
    (Double/isNaN x) Double/NaN
    (Double/isInfinite x) (if (pos? x) 0.0 1.0)
    (pos? x) (* 0.5 (gamma-q 0.5 (/ (* x x) 2.0)))
    :else (- 1.0 (phi x))))

(defn phi-inv
  "The standard normal quantile: Acklam's approximation and one Halley step.
  The limits at 0 and 1 are ±∞, returned before either, as both are
  undefined at the endpoints; a NaN, or a probability outside [0, 1],
  stays undefined (NaN), as in scipy."
  ^double [^double p]
  (cond
    (zero? p) Double/NEGATIVE_INFINITY
    (== p 1.0) Double/POSITIVE_INFINITY
    (or (Double/isNaN p) (< p 0.0) (> p 1.0)) Double/NaN
    :else (let [x (m/normal-quantile p)
                e (- (phi x) p)
                u (* e (Math/sqrt (* 2.0 Math/PI)) (Math/exp (/ (* x x) 2.0)))]
            (- x (/ u (+ 1.0 (/ (* x u) 2.0)))))))

(defn- beta-cf-terms
  "The terms the incomplete beta's fraction may take: near the mean it needs
  about 4.5 (a + b)^(1/3) of them (measured: 116 at a = b = 1e4, 2282 at
  1e8, 45243 at 1e12), so 50 (a + b)^(1/3), and 1000 at least, as before."
  ^long [^double a ^double b]
  (long (min max-terms (max 1000.0 (* 50.0 (Math/cbrt (+ a b)))))))

(defn- beta-cf
  "The continued fraction of the regularized incomplete beta (NR 6.4).
  Throws once it has taken `beta-cf-terms` without converging."
  ^double [^double a ^double b ^double x]
  (let [tiny 1e-300 cap (beta-cf-terms a b)
        qab (+ a b) qap (+ a 1.0) qam (- a 1.0)
        fix (fn [^double v] (if (< (Math/abs v) tiny) tiny v))
        d0 (/ 1.0 (fix (- 1.0 (/ (* qab x) qap))))]
    (loop [mm 1 c 1.0 d d0 h d0]
      (let [m2 (* 2 mm)
            aa (/ (* mm (- b mm) x) (* (+ qam m2) (+ a m2)))
            d (/ 1.0 (fix (+ 1.0 (* aa d))))
            c (fix (+ 1.0 (/ aa c)))
            h (* h d c)
            aa (- (/ (* (+ a mm) (+ qab mm) x) (* (+ a m2) (+ qap m2))))
            d (/ 1.0 (fix (+ 1.0 (* aa d))))
            c (fix (+ 1.0 (/ aa c)))
            del (* d c)
            h (* h del)]
        (cond
          (< (Math/abs (- del 1.0)) 1e-16) h
          (> mm cap) (throw (unconverged "beta-inc" cap {:a a :b b :x x}))
          :else (recur (inc mm) c d h))))))

(defn beta-inc
  "The regularized incomplete beta I_x(a, b)."
  ^double [^double a ^double b ^double x]
  (cond
    (<= x 0.0) 0.0
    (>= x 1.0) 1.0
    :else
    (let [front (Math/exp (+ (- (m/log-gamma (+ a b)) (m/log-gamma a) (m/log-gamma b))
                             (* a (Math/log x)) (* b (Math/log1p (- x)))))]
      (if (< x (/ (+ a 1.0) (+ a b 2.0)))
        (/ (* front (beta-cf a b x)) a)
        (- 1.0 (/ (* front (beta-cf b a (- 1.0 x))) b))))))

(declare log-sigma)

(defn- beta-lower-at-logit
  "I_x(a, b) for x = σ(w), w <= 0, to relative accuracy however deep the
  lower tail: the front factor x^a (1-x)^b / B(a, b) from ln x = ln σ(w)
  and ln(1 - x) = ln σ(-w) (`log-sigma`), never from x itself, which
  underflows to 0 below w = -745 while x^a is still representable for a
  small a (Beta(0.02, 1) at -800: 1.1e-7); and the continued fraction at
  x, which is 1 to far beyond double precision once x has underflowed. The
  switch between the fraction and its complement is Numerical Recipes';
  the complement's argument 1 - x = σ(-w) is read there as expit(-w), not
  as 1 - x. Returns a function of w for one shape, its ln B(a, b) taken
  once."
  [^double a ^double b]
  (let [neg-log-beta (- (m/log-beta a b))
        switch (/ (+ a 1.0) (+ a b 2.0))]
    (fn ^double [^double w]
      (let [x (m/expit w)
            front (Math/exp (+ neg-log-beta (* a (log-sigma w)) (* b (log-sigma (- w)))))]
        (if (< x switch)
          (/ (* front (beta-cf a b x)) a)
          (- 1.0 (/ (* front (beta-cf b a (m/expit (- w)))) b)))))))

(defn beta-inc-at-logit-fn
  "`beta-inc-at-logit` for one shape, as a function of w: what a caller
  reading one cdf at many logits takes, as it pays for ln B(a, b) once.
  The same arithmetic, so the same digits."
  [a b]
  (let [lower (beta-lower-at-logit a b) upper (beta-lower-at-logit b a)]
    (fn ^double [^double w]
      (cond
        (Double/isNaN w) Double/NaN
        (<= w 0.0) (lower w)
        :else (- 1.0 (upper (- w)))))))

(defn beta-inc-at-logit
  "The regularized incomplete beta I_x(a, b) at x = σ(w), read at the
  logit: `beta-lower-at-logit` at or below 0, its mirror image above, so a
  deep lower tail keeps its relative accuracy where x itself would
  underflow. 0 at -inf, 1 at +inf, NaN for NaN; near 1 it is as resolved
  as a double that close to 1 can be (`beta-sf-at-logit` for the upper
  tail itself)."
  ^double [^double a ^double b ^double w]
  (cond
    (Double/isNaN w) Double/NaN
    (<= w 0.0) ((beta-lower-at-logit a b) w)
    :else (- 1.0 ((beta-lower-at-logit b a) (- w)))))

(defn beta-sf-at-logit
  "1 - I_x(a, b) at x = σ(w), the upper tail, to relative accuracy however
  deep: `beta-inc-at-logit` with the arms swapped and the logit negated."
  ^double [^double a ^double b ^double w]
  (cond
    (Double/isNaN w) Double/NaN
    (>= w 0.0) ((beta-lower-at-logit b a) (- w))
    :else (- 1.0 ((beta-lower-at-logit a b) w))))

(defn t-cdf
  "The cdf of Student's t with nu degrees of freedom."
  ^double [^double x ^double nu]
  (let [tail (* 0.5 (beta-inc (/ nu 2.0) 0.5 (/ nu (+ nu (* x x)))))]
    (if (pos? x) (- 1.0 tail) tail)))

(defn beta-inc-inv
  "The x with I_x(a, b) = p: bisection on [0, 1], which I_x is monotone
  over, to within 1e-15 of the root (60 halvings)."
  ^double [^double a ^double b ^double p]
  (cond
    (<= p 0.0) 0.0
    (>= p 1.0) 1.0
    :else (loop [lo 0.0 hi 1.0 i 0]
            (let [mid (* 0.5 (+ lo hi))]
              (if (>= i 60)
                mid
                (if (< (beta-inc a b mid) p) (recur mid hi (inc i)) (recur lo mid (inc i))))))))

(defn beta-pdf
  "The density of Beta(a, b) at x in (0, 1)."
  ^double [^double a ^double b ^double x]
  (Math/exp (- (+ (* (- a 1.0) (Math/log x)) (* (- b 1.0) (Math/log1p (- x)))) (m/log-beta a b))))

;; --- stable integration on (0, 1) -----------------------------------------------------------------

(defn gauss-legendre
  "[nodes weights] of the n-point Gauss-Legendre rule on [-1, 1]: each node
  a root of the Legendre polynomial P_n, found by Newton's method from
  Tricomi's estimate, P_n and its derivative by the three-term recurrence;
  the weight 2 / ((1 - x²) P_n'(x)²)."
  [n]
  (let [n (long n)
        legendre (fn [^double x]
                   ;; [P_n(x) P_n'(x)]
                   (loop [j 1 p0 1.0 p1 x]
                     (if (< j n)
                       (recur (inc j) p1 (/ (- (* (+ (* 2 j) 1) x p1) (* j p0)) (inc j)))
                       [p1 (/ (* n (- (* x p1) p0)) (- (* x x) 1.0))])))
        roots (for [i (range 1 (inc n))]
                (loop [x (Math/cos (/ (* Math/PI (- i 0.25)) (+ n 0.5))) it 0]
                  (let [[p dp] (legendre x)
                        x' (- x (/ p dp))]
                    (if (or (< (Math/abs (- x' x)) 1e-15) (> it 100))
                      (let [[_ dp] (legendre x')] [x' (/ 2.0 (* (- 1.0 (* x' x')) dp dp))])
                      (recur x' (inc it))))))]
    [(mapv first roots) (mapv second roots)]))

(defn- log-sigma
  "ln σ(t) for σ the logistic function: min(t, 0) - log1p(e^-|t|), so the
  argument of log1p never leaves [0, 1] and the value is right in both
  tails, where it is -e^-t and t."
  ^double [^double t]
  (- (min t 0.0) (Math/log1p (Math/exp (- (Math/abs t))))))

(defn- log-1+cosh
  "ln(1 + cosh x) = ln 2 + 2 ln cosh(x/2): through log1p(2 sinh²(x/4)), exact
  near 0, up to |x| 350, where sinh still fits; as |x| - ln 2 + 2 log1p(e^-|x|)
  beyond, exact where cosh(x/2) is e^|x|/2 to rounding."
  ^double [^double x]
  (let [ax (Math/abs x)]
    (if (< ax 350.0)
      (let [s (Math/sinh (* 0.25 x))]
        (+ 0.6931471805599453 (* 2.0 (Math/log1p (* 2.0 (* s s))))))
      (- (+ ax (* 2.0 (Math/log1p (Math/exp (- ax))))) 0.6931471805599453))))

(defn- log-sigma-diff
  "D = ln σ(t) - ln σ(t*) = ln[σ(t) / σ(t*)]: as log1p of σ(-t) (e^(t - t*) - 1),
  which keeps relative precision while that is small, wherever a density of
  large parameters has mass; as the log-sum-exp of ln σ(t) and (t - t*) +
  ln σ(-t), a sum of two positives each read as a log by `log-sigma`, once
  the first form's argument would approach -1 (written in exponentials those
  two terms overflow or underflow on their own: a Beta(0.01, 1) node at
  -800 against its mode read log 0 here, an infinite density and a NaN
  comparison); and as the difference of the two ln σ past t - t* = 700 or
  t = 700, where expm1 or exp overflows: D is then above 699, or σ(t) is
  within e^-700 of 1 and the other term carries D, so the subtraction
  loses no digit of it."
  ^double [^double t ^double t*]
  (let [d (- t t*)]
    (if (or (> d 700.0) (> t 700.0))
      (- (log-sigma t) (log-sigma t*))
      (let [p (/ (Math/expm1 d) (+ 1.0 (Math/exp t)))]
        (if (>= (+ 1.0 p) 1e-3)
          (Math/log1p p)
          (let [l (log-sigma t) l' (+ d (log-sigma (- t)))]
            (if (>= l l')
              (+ l (Math/log1p (Math/exp (- l' l))))
              (+ l' (Math/log1p (Math/exp (- l l')))))))))))

(defn- log-sigma-diff-sum
  "S = D(w, w*) + D(-w, -w*) = ln[(1 + cosh w*) / (1 + cosh w)]: near the
  mode as log1p of the difference of the cosh's written as a product of
  sinh's, so a small S keeps every digit; elsewhere as the difference of the
  two ln(1 + cosh), where S is large enough for that to be enough."
  ^double [^double w ^double w*]
  (if (and (<= (Math/abs (- w w*)) 1.0) (<= (Math/abs w) 350.0) (<= (Math/abs w*) 350.0))
    (Math/log1p (/ (* 2.0 (Math/sinh (* 0.5 (+ w w*))) (Math/sinh (* 0.5 (- w* w))))
                  (+ 1.0 (Math/cosh w))))
    (- (log-1+cosh w*) (log-1+cosh w))))

(declare beta-logit-mode)

(defn beta-logit-log-density-fn
  "ln of Beta(a, b)'s density in logit space, as a function of w: with p =
  σ(w) and the Jacobian dp/dw = σ(w) σ(-w) folded in, a ln σ(w) + b ln σ(-w)
  - ln B(a, b), written relative to its mode w* = ln(a/b) as

    ln g(w*) + (a - b) D(w, w*) + b S(w, w*),

  D = ln σ(w) - ln σ(w*) and S the same sum for -w (`log-sigma-diff`,
  `log-sigma-diff-sum`), each evaluated so that its relative error is a few
  1e-16. The error of ln g(w) is then 1e-16 of its drop below the mode, not
  1e-16 of a + b: with a and b of 1e6 the direct form rounds the two O(1)
  log-sigmas to 1e-16 and multiplies by 1e6, a 1e-10 noise in g that no
  relative tolerance can resolve. The constant ln g(w*) carries whatever
  error ln B(a, b) has (its three log-gammas cancel to 1e-9 at a = b = 1e6);
  the integrators below divide by the mass they measure, which cancels it.

  For a < b it is the mirror image, Beta(b, a) at -w, the same function:
  written as above, a slow tail toward -inf (rate a, Beta(0.001, 1000))
  is the sum of two terms of size b|w| that cancel to a|w|, and their
  rounding, 1e-16 b|w|, swamps the density's own; mirrored, the two terms
  share a sign. The constants (w*, ln B, the two ln σ(±w*)) are taken
  once, for a caller reading the density at many logits."
  [a b]
  (if (< a b)
    (let [mirror (beta-logit-log-density-fn b a)]
      (fn ^double [^double w] (mirror (- w))))
    (let [w* (beta-logit-mode a b)
          a-b (- a b)
          at-mode (* a (log-sigma w*))
          at-mode' (* b (log-sigma (- w*)))
          neg-log-beta (- (m/log-beta a b))]
      (fn ^double [^double w]
        (+ (* a-b (log-sigma-diff w w*))
           (* b (log-sigma-diff-sum w w*))
           at-mode at-mode' neg-log-beta)))))

(defn beta-logit-log-density
  "`beta-logit-log-density-fn` of Beta(a, b), read at w."
  ^double [^double a ^double b ^double w]
  ((beta-logit-log-density-fn a b) w))

(defn beta-logit-mode
  "Where that density peaks, for every a, b > 0: ln(a / b), as the log of the
  ratio while it is representable and as the difference of the logs beyond."
  ^double [^double a ^double b]
  (let [r (/ a b)]
    (if (and (pos? r) (< r ##Inf))
      (Math/log r)
      (- (Math/log a) (Math/log b)))))

(defn beta-logit-scale
  "Its width near the mode: the curvature of the log density there, a b /
  (a + b), inverted and rooted, sqrt(1/a + 1/b)."
  ^double [^double a ^double b]
  (Math/sqrt (+ (/ a) (/ b))))

(defn- bisect-fall
  "A logit in [outer, inner] where the monotone `fall` has reached `drop`:
  `outer` is a point whose fall exceeds it and `inner` the mode, whose fall
  is 0; bisection until the fall is within 1/4 below `drop` (no range edge
  needs it closer), at most 60 halvings, or `outer` itself when its fall is
  already within it."
  [fall drop outer inner]
  (if (<= (fall outer) drop)
    outer
    (loop [o outer in inner k 0]
      (let [mid (* 0.5 (+ o in))]
        (if (or (>= k 60) (= mid o) (= mid in))
          in
          (let [f (fall mid)]
            (cond
              (> f drop) (recur mid in (inc k))
              (>= f (- drop 0.25)) mid
              :else (recur o mid (inc k)))))))))

(defn beta-logit-range
  "[lo hi] in logit space holding all but about e^-40 of Beta(a, b): each
  end where the log density has fallen 40 below its peak. The log density
  is concave, so the mass beyond a point where it has fallen by f is at
  most e^-f / (1 - e^-f) of the mass between it and the mode. The point is
  found by bisection from a bracket: the mode and, each way, 40 of the
  larger of the scale and the reciprocal of that tail's decay rate (a
  toward -inf, b toward +inf), doubled until the fall there exceeds 40.
  That bracket alone was the range once, and is far too wide on the steep
  side of a small-shape density, where the scale is set by the small shape:
  Beta(1000, 0.001)'s reached 1250 below a mode the density falls e^-40
  from within 11, and a 10-point rule over it saw only underflow. `fall`,
  when given, replaces the 40 (a cdf table read e^-15 below the peak needs
  its range e^-55 deeper still for the mass beyond it not to show)."
  ([a b] (beta-logit-range a b 40.0))
  ([a b fall-to]
  (let [mode (beta-logit-mode a b)
        s (beta-logit-scale a b)
        ld (beta-logit-log-density-fn a b)
        peak (ld mode)
        fall (fn [^double w] (- peak (ld w)))
        edge (fn [^double step]
               (loop [d step k 0]
                 (let [o (+ mode d)]
                   (if (or (>= k 64) (Double/isInfinite o) (> (fall o) fall-to))
                     (bisect-fall fall fall-to o mode)
                     (recur (* 2.0 d) (inc k))))))]
    [(edge (- (* 40.0 (max s (/ a))))) (edge (* 40.0 (max s (/ b))))])))

;; --- adaptive Gauss-Legendre in one dimension -----------------------------------------------------------------

(def ^:private rule-10
  "[nodes weights] of the 10-point Gauss-Legendre rule, built once."
  (delay (gauss-legendre 10)))

(defn- rule-10-on
  "The 10-point rule over [lo, hi]."
  ^double [g ^double lo ^double hi]
  (let [[xs ws] @rule-10
        c (* 0.5 (+ lo hi)) h (* 0.5 (- hi lo))]
    (* h (reduce + (map (fn [^double x ^double w] (* w (g (+ c (* h x))))) xs ws)))))

(defn- below-normal?
  "|x| under the smallest normal double, where rounding is no longer a fixed
  relative share of the value and no relative tolerance can be met."
  [^double x]
  (< (Math/abs x) 2.2250738585072014E-308))

(defn beta-logit-noise
  "The relative rounding of Beta(a, b)'s logit-space density: its log is a
  softplus scaled by a or b, so an absolute error of some 1e-16 in the
  softplus leaves the density good to about 3e-19 (a + b) relative (3e-13
  for a + b = 1e6, as measured), and never better than 1e-15. A panel
  whose halves agree with it to within this share is resolved as far as
  the integrand can be; past a + b = 3e9 that share exceeds 1e-12, and no
  integration can return the probability to 1e-12."
  ^double [^double a ^double b]
  (max 1e-15 (* 3e-19 (+ a b))))

(defn adaptive-panels
  "[lo mid hi left right depth under-floor?] for each leaf of an adaptive
  bisection of [u, v] under g: a 10-point Gauss-Legendre rule on the whole
  span and on its two halves, a span kept whole once the two agree with
  the rule on it to within max(floor, `noise` at the panel's mid times the
  panel's mass), where `noise` is the integrand's own relative rounding (a
  number, or a function of w when it varies along the span, read at the
  panel's mid) and the floor is the `floor` given, else `noise` at u times
  the mass of the whole [u, v], or 1e-300 when that mass is NaN, below the
  smallest normal double or the noise at u is not positive: the mass below
  which a panel cannot move the whole. A leaf's last element says whether
  its mass is at or below the floor: such a leaf is kept whatever its
  halves say, and its value is only as good as one rule on a span that
  wide. A panel is never kept merely for being small: a rule's value on a
  steep panel underestimates its mass without bound, so a panel the rule
  cannot resolve is cut, and a tail is resolved relative to whatever floor
  it is given. A span is also kept whole once it has been cut 50 times,
  when its mass is NaN or below the smallest normal double (a panel whose
  mass has underflowed cannot be measured and is negligible beside any
  panel that can), when its midpoint coincides with an end (no
  representable split), or when the leaf budget of 20000 is spent (shared
  by the whole bisection: a half spends what the other left), which bounds
  every shape; the budget is never reached by a shape whose leaves are
  counted in the hundreds. A panel is also kept when it is
  rounding-limited: its halves' disagreement is no less than half its
  parent's disagreement relative to the parent's mass, scaled to this
  panel's own, and no more than 64 times the rounding model's share of
  this panel, for cutting cannot resolve what is the samples' rounding
  (measured: the density's own rounding sits at up to 36 times its
  pointwise estimate, at a few points, Beta(5, 1) at w = -6.9 among them),
  while a panel the rule cannot resolve improves by a large factor with
  every cut and is never caught. Smooth integrands converge in a handful
  of cuts per scale, tails included; u = v gives no leaves. `top`, when
  given, is the 10-point rule over [u, v] already taken by the caller."
  ([g u v noise] (adaptive-panels g u v noise nil))
  ([g u v noise floor] (adaptive-panels g u v noise floor nil))
  ([g u v noise floor top]
   (let [nz (fn [^double w] (if (ifn? noise) (noise w) noise))
         top (or top (rule-10-on g u v))
         floor (or floor (if (and (= top top) (not (below-normal? top)) (pos? (nz u)))
                          (* (nz u) (Math/abs top))
                          1e-300))
         sub (fn sub [lo hi w d budget pd]
               (let [mid (* 0.5 (+ lo hi))
                     left (rule-10-on g lo mid) right (rule-10-on g mid hi)
                     disc (Math/abs (- (+ left right) w))
                     nz-mid (nz mid)
                     ;; unresolved: kept for being below the floor, so its
                     ;; value is only as good as the rule on a span that wide;
                     ;; one kept as rounding-limited is as resolved as the
                     ;; integrand's own rounding allows
                     leaf [lo mid hi left right d (<= (Math/abs w) floor)]]
                 (if (or (<= budget 0) (>= d 50) (not= w w) (below-normal? w)
                         (= mid lo) (= mid hi)
                         (<= disc (max floor (* nz-mid (Math/abs w))))
                         ;; rounding-limited: no better than the parent, and
                         ;; within 64 times the model, which a panel the rule
                         ;; cannot resolve never is
                         (and pd (>= disc (* 0.5 pd (Math/abs w)))
                              (<= disc (* 64.0 nz-mid (Math/abs w)))))
                   [leaf]
                   (let [l (vec (sub lo mid left (inc d) (dec budget) (/ disc (Math/abs w))))
                         r' (vec (sub mid hi right (inc d) (- budget (count l)) (/ disc (Math/abs w))))]
                     (into l r')))))]
     (if (= u v) [] (sub u v top 0 20000 nil)))))

(defn beta-logit-breakpoints
  "Initial breakpoints for integrating against Beta(a, b) in logit space:
  ±1, ±2, ... ±32 when a tail decays at a rate under 1 (min(a, b) < 1), none
  otherwise. Such a tail is up to tens of thousands of logits long, while
  ln σ(±w) bends within a few logits of 0: a panel that long and its two
  halves miss that bend alike, agree, and are kept unresolved (Beta(0.001,
  0.001) against a uniform read 0.500346 for 1/2). Past 32 the bend is
  e^-32 of the slope and no panel can miss it by more."
  [a b]
  (if (< (min a b) 1.0)
    [-32.0 -16.0 -8.0 -4.0 -2.0 -1.0 1.0 2.0 4.0 8.0 16.0 32.0]
    []))

(defn adaptive-panels-over
  "`adaptive-panels` over [u, v] cut first at each of `splits` inside it,
  every piece held to one floor: `noise` at u times the summed 10-point
  rules of the pieces (1e-300 when that is NaN or sub-normal), so a piece
  of the tail is resolved relative to the whole, not to itself."
  [g u v noise splits]
  (let [pts (vec (concat [u] (sort (distinct (filter #(< u % v) splits))) [v]))
        pieces (partition 2 1 pts)
        nz (if (ifn? noise) (noise u) noise)
        tops (mapv (fn [[lo hi]] (rule-10-on g lo hi)) pieces)
        top (reduce + 0.0 tops)
        floor (if (and (= top top) (not (below-normal? top)) (pos? nz))
                (* nz (Math/abs top))
                1e-300)]
    (if (= u v)
      []
      (vec (mapcat (fn [[lo hi] t] (adaptive-panels g lo hi noise floor t)) pieces tops)))))

(defn adaptive-integral
  "The integral of g over [u, v] as the sum of `adaptive-panels-over`'s
  leaves, each its own two 10-point rules, so the value carries the halves'
  accuracy. `noise` is the integrand's own relative rounding (see
  `adaptive-panels`); a smooth integrand exact to the last digit takes the
  default 1e-15. `splits`, a number or a collection, are initial
  breakpoints (those within (u, v) are used): a panel with a concentrated
  integrand's peak at one end resolves far faster than one straddling it,
  and a feature far narrower than the span is found only if a breakpoint
  lands near it."
  (^double [g ^double u ^double v] (adaptive-integral g u v 1e-15))
  (^double [g ^double u ^double v noise] (adaptive-integral g u v noise []))
  (^double [g ^double u ^double v noise splits]
   (reduce (fn [^double s leaf] (+ s (leaf 3) (leaf 4))) 0.0
           (adaptive-panels-over g u v noise (if (number? splits) [splits] splits)))))

;; --- the beta cdf in logit space -------------------------------------------------------------------

(defn beta-logit-central-range
  "[lo hi] in logit space where Beta(a, b)'s density is within `drop` of its
  peak: the mode and, each way, the logit at which ln g has fallen by
  `drop` (to within 1/4), by bisection on the concave log density between
  the mode and the end of `beta-logit-range`, whose fall is 40. The cdf
  table below is exact to a few 1e-14 relative here and loses digits
  beyond it, as its leaves are then kept only for being under its floor."
  [a b drop]
  (let [mode (beta-logit-mode a b)
        ld (beta-logit-log-density-fn a b)
        peak (ld mode)
        fall (fn [^double w] (- peak (ld w)))
        [lo hi] (beta-logit-range a b)]
    [(bisect-fall fall drop lo mode) (bisect-fall fall drop hi mode)]))

(def ^:private table-fall
  "How far below its peak the density falls at the ends of a cdf table: 80,
  so the mass the table leaves out is e^-65 of its cdf where that density
  has fallen 15, the edge of the central range a consumer reads it over (at
  the 40 that `beta-logit-range` gives an integral, that share was e^-25,
  1.1e-11 relative at the edge)."
  80.0)

(defn beta-logit-cdf
  "Beta(a, b)'s cdf over logit space as a cumulative table, a map built when
  called (tens of leaves, a millisecond or less; a caller reading one arm's
  cdf against many others keeps the map): the adaptive leaves of its stable
  logit-space density over `beta-logit-range` to a fall of `table-fall`,
  split at the mode and at `beta-logit-breakpoints`, with the mass below
  each of them, and the total. The lower tail is kept at its own scale
  rather than rounded to 0, and the upper tail is the table's own mass
  rather than 1 minus something, so a concentrated posterior's cdf loses no
  digit anywhere; normalizing by the total is what makes the result exact
  under a constant error in ln B.

  Stopping rule: `adaptive-panels-over` the density with `beta-logit-noise`
  as its relative tolerance, each of the two halves ([lo, mode], [mode, hi])
  with the floor that is that noise times the half's own mass: a panel
  kept once its halves agree with it to within max(floor, that noise read
  at the panel's mid times its mass), when rounding-limited, after 50
  cuts, when its mass is NaN or sub-normal or its midpoint coincides with
  an end, or at 20000 leaves in a piece. Measured against closed forms and
  brute-force integrals, the table's relative error is a few 1e-15 over
  `beta-logit-central-range` at a fall of 15, its edge included, and grows
  quickly beyond it (8e-7 four logits past that edge for Beta(5, 1)), since
  a leaf under the floor is one rule on a wide span: a consumer takes
  `beta-inc` beyond that range, and `augur.beta/prob-greater` does. Unrepresentable limiting
  case: past a + b of about 3e9 the density's own relative rounding exceeds
  1e-12, so no integration can return the probability to 1e-12."
  [a b]
  (let [ld (beta-logit-log-density-fn a b)
        g (fn [^double w] (Math/exp (ld w)))
        [lo hi] (beta-logit-range a b table-fall)
        mode (beta-logit-mode a b)
        noise (beta-logit-noise a b)
        splits (beta-logit-breakpoints a b)
        ;; the mode is an initial breakpoint: a panel straddling the peak of
        ;; a concentrated density is resolved far more slowly than one with
        ;; the peak at an end, and a symmetric one straddling its mode can
        ;; spend its whole budget before either half is accepted
        leaves (if (< lo mode hi)
                 (into (adaptive-panels-over g lo mode noise splits)
                       (adaptive-panels-over g mode hi noise splits))
                 (adaptive-panels-over g lo hi noise splits))
        cum (vec (reductions + 0.0 (map (fn [leaf] (+ (leaf 3) (leaf 4))) leaves)))]
    {:g g :leaves leaves :cum cum :lo lo :hi hi :total (peek cum)}))

(defn beta-logit-cdf-at
  "The realized table's cdf at w, in [0, 1]: 0 below its range, 1 above,
  else the mass below w's leaf plus one 10-point rule from the nearest of
  that leaf's lo, mid and hi, each a point the leaf's own masses were
  measured at, so the cdf is continuous across leaves, all over the
  table's total."
  ^double [table w]
  (let [{:keys [g leaves cum lo hi total]} table]
    (cond
      (<= w lo) 0.0
      (>= w hi) 1.0
      (zero? total) 0.0
      :else (let [n (count leaves)
                  i (loop [l 0 h (dec n)]
                      (if (= l h)
                        l
                        (let [mid (quot (+ l h) 2)]
                          (if (< w ((leaves mid) 2)) (recur l mid) (recur (inc mid) h)))))
                  [l m h left right] (leaves i)]
              (/ (+ (cum i)
                    (if (<= w m)
                      (rule-10-on g l w)
                      (+ left (rule-10-on g m w))))
                 total)))))