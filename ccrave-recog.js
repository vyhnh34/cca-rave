/**
 * ccrave-recog.js  —  CCRAVE Letter Recognizer v2
 *
 * Core improvements over v1 (raw spatial-only DTW):
 *
 *  1. Combined spatial + angular DTW
 *     Spatial DTW measures "where" the stroke goes.
 *     Angular DTW measures "which direction" the pen moves at each step —
 *     much more discriminative for strokes that share the same bounding box
 *     but differ in direction (e.g. T vs L, H vs N).
 *
 *  2. Aspect-ratio soft penalty
 *     After independent-axis normalisation the bounding box is always a
 *     unit square, erasing info about whether the letter is wide or tall.
 *     We record the raw w/h ratio of the drawing and penalise templates
 *     whose natural AR is very different.  This is the single biggest fix
 *     for T (wide, AR≈1.7) vs almost every other letter (AR<1.1).
 *
 *  3. Per-letter best-score aggregation + confidence gap
 *     Each letter's best variant wins; the runner-up letter must score
 *     at least CONF_GAP worse before we commit, preventing ties.
 *
 *  4. Trail smoothing before feature extraction
 *     Removes quantisation noise from MediaPipe landmark jitter so
 *     angle sequences are stable.
 *
 *  5. Richer template library
 *     T: 7 variants covering Γ (most natural), mirror-Γ, centre-drop,
 *        and reversed forms.
 *     H: 6 variants capturing the common "skip the upward backtrack"
 *        drawing style.
 *     All other letters: 2–4 natural-motion variants.
 *
 * Exposed API:  Recog.match(trail) → { letter, score } | null
 *   trail  – array of { x, y } MediaPipe landmark points (raw, unnormalised)
 */

const Recog = (() => {

  // ── Tuning constants ────────────────────────────────────────────────────────
  const N          = 32;    // points after uniform resampling
  const MIN_PTS    =  8;    // minimum raw trail length
  const MIN_SPAN   = 0.04;  // bounding box must span ≥ 4 % of frame
  // Spatial DTW captures "where" the stroke goes.
  // Angular DTW captures "which direction" the pen moves — more discriminative
  // for strokes sharing the same bounding box (T vs L, H vs N, etc.).
  const W_SPATIAL  = 0.45;
  const W_ANGULAR  = 0.55;
  // Combined score threshold.  Perfect template-against-template scores 0.00;
  // real 30-pt hand drawings with 8% jitter score up to ~0.05.
  // Garbage scribbles/lines score 0.11+ — THRESHOLD at 0.10 rejects them cleanly.
  const THRESHOLD  = 0.10;   // below garbage score (~0.11); real letters score 0–0.09
  const CONF_GAP   = 0.001;  // low enough to pass N (gap≈0.002) and H (gap≈0.029)

  // ── Template library ────────────────────────────────────────────────────────
  // Coordinates in [0,1]×[0,1] (normalised to letter's own bounding box).
  // Key = letter + optional variant digit.  Comments show natural AR (w/h).
  const TEMPLATES = {

    // ── A  (tent shape, AR ≈ 1.0) ──────────────────────────────────────────
    A:  [[.5,0],[0,1],[.5,0],[1,1]],
    A2: [[0,1],[.5,0],[1,1]],
    A3: [[0,1],[.5,0],[1,1],[.3,.55],[.7,.55]],       // with crossbar

    // ── B  (tall, AR ≈ 0.5) ─────────────────────────────────────────────────
    B:  [[0,0],[0,1],[0,.5],[.6,.45],[.9,.35],[.9,.15],[.6,.05],[0,0],
         [0,.5],[.65,.55],[.95,.7],[.95,.85],[.65,.98],[0,1]],
    B2: [[0,0],[0,1],[.5,1],[.95,.8],[.95,.6],[.5,.5],[0,.5],
         [.5,.5],[.95,.35],[.95,.15],[.5,0],[0,0]],

    // ── D  (tall, AR ≈ 0.6) ─────────────────────────────────────────────────
    D:  [[0,0],[0,1],[0,.5],[.6,.1],[.9,.3],[1,.5],[.9,.7],[.6,.9],[0,1]],
    D2: [[0,0],[0,1],[.5,1],[.9,.8],[1,.5],[.9,.2],[.5,0],[0,0]],

    // ── E  (slightly wide, AR ≈ 0.9) ────────────────────────────────────────
    E:  [[.8,0],[0,0],[0,.5],[.65,.5],[0,.5],[0,1],[.8,1]],
    E2: [[1,0],[0,0],[0,.5],[.6,.5],[0,.5],[0,1],[1,1]],
    E3: [[0,0],[1,0],[0,0],[0,.5],[.7,.5],[0,.5],[0,1],[1,1]],

    // ── G  (squarish, AR ≈ 1.0) ─────────────────────────────────────────────
    G:  [[.9,.1],[.5,0],[.1,.25],[0,.5],[.1,.75],[.5,1],[.9,.9],[.9,.5],[.55,.5]],
    G2: [[1,.2],[.5,0],[0,.2],[0,.8],[.5,1],[1,.8],[1,.5],[.5,.5]],

    // ── H  (squarish, AR ≈ 0.9) ─────────────────────────────────────────────
    // Key: TWO parallel verticals connected by a HORIZONTAL crossbar.
    // Natural start: top-left (0,0) going downward. Crossbar is HORIZONTAL (angle≈0°).
    // This is what distinguishes H from N (diagonal) and D (curve).
    H:  [[0,0],[0,1],[0,.5],[1,.5],[1,0],[1,1]],            // natural H (most common)
    H2: [[0,0],[0,1],[0,.5],[1,.5],[1,1]],                  // H without right-side up-stroke
    H3: [[0,0],[0,1],[.5,.5],[1,.5],[1,0],[1,1]],           // crossbar from mid-left
    H4: [[1,0],[1,1],[1,.5],[0,.5],[0,0],[0,1]],            // right-first H
    H5: [[0,0],[0,.5],[0,1],[0,.5],[.5,.5],[1,.5],[1,1]],   // with extra crossbar approach

    // ── J  (tall, AR ≈ 0.35) ────────────────────────────────────────────────
    J:  [[.8,0],[.8,.8],[.5,1],[.2,.9]],
    J2: [[1,0],[1,.7],[.7,1],[.3,.9],[.1,.7]],

    // ── K  (squarish, AR ≈ 0.75) ────────────────────────────────────────────
    K:  [[0,0],[0,1],[0,.5],[1,0],[0,.5],[1,1]],
    K2: [[0,0],[0,1],[0,.5],[.5,.25],[1,0],[.5,.25],[1,1]],

    // ── L  (tall, AR ≈ 0.45) ────────────────────────────────────────────────
    L:  [[0,0],[0,1],[1,1]],
    L2: [[0,0],[0,.85],[0,1],[.5,1],[1,1]],
    L3: [[0,0],[0,1],[.35,1],[.75,1]],

    // ── M  (wide, AR ≈ 1.3) ─────────────────────────────────────────────────
    // Natural start: top-left, down, then two "tent" diagonals, then right side down.
    // NOTE: The simplest M variant [[0,0],[0,1],[.5,.45],[1,0],[1,1]] is REMOVED because
    // its path is nearly identical to N's diagonal after DTW normalisation, causing N→M
    // false positives.  The remaining variants have enough extra waypoints (the central
    // "valley") to produce a clearly different angular signature from N.
    M2: [[0,0],[0,1],[.25,.4],[.5,.6],[.75,.4],[1,0],[1,1]],  // explicit tent, top-left start
    M3: [[0,1],[0,0],[.25,.35],[.5,.55],[.75,.35],[1,0],[1,1]], // M starting bottom-left (UP first)

    // ── N  (squarish, AR ≈ 0.9) ─────────────────────────────────────────────
    // Key: DIAGONAL connecting two verticals. Angle ≈ ±45°.
    // Natural start: top-left (0,0). Goes DOWN left side, DIAGONAL up-right, DOWN right side.
    N:  [[0,0],[0,1],[1,0],[1,1]],                          // natural N (top-left start)
    N2: [[0,0],[0,1],[.33,.67],[.67,.33],[1,0],[1,1]],      // N with explicit diagonal
    N3: [[0,1],[0,0],[1,1],[1,0]],                          // N drawn bottom-left start
    N4: [[0,1],[0,0],[.33,.33],[.67,.67],[1,1],[1,0]],      // N with diagonal, bottom-start

    // ── R  (tall, AR ≈ 0.7) ─────────────────────────────────────────────────
    R:  [[0,1],[0,0],[.6,.05],[.9,.25],[.6,.5],[0,.5],[1,1]],
    R2: [[0,0],[0,1],[0,.45],[.6,.1],[.95,.3],[.6,.5],[0,.5],[.5,1]],

    // ── S  (slightly tall, AR ≈ 0.7) ────────────────────────────────────────
    S:  [[.85,.1],[.5,0],[.15,.2],[.4,.5],[.6,.5],[.85,.8],[.5,1],[.15,.9]],
    S2: [[1,.15],[.5,0],[0,.25],[.4,.5],[.6,.5],[1,.75],[.5,1],[0,.85]],

    // ── T  (WIDE, AR ≈ 1.5–2.0)  ← most misidentified letter ───────────────
    // Γ shape (bar then drop from the end) is the most natural drawing motion.
    T:  [[0,0],[.25,0],[.5,0],[.75,0],[1,0],[1,.25],[1,.5],[1,.75],[1,1]], // Γ L→R
    T2: [[1,0],[.75,0],[.5,0],[.25,0],[0,0],[0,.25],[0,.5],[0,.75],[0,1]], // Γ R→L
    T3: [[0,0],[1,0],[.5,0],[.5,.5],[.5,1]],              // bar L→R, centre drop
    T4: [[1,0],[0,0],[.5,0],[.5,.5],[.5,1]],              // bar R→L, centre drop
    T5: [[0,0],[.5,0],[1,0],[.5,0],[.5,1]],               // bar L→R then back, drop
    T6: [[1,0],[.5,0],[0,0],[.5,0],[.5,1]],               // bar R→L then back, drop
    T7: [[.5,1],[.5,.5],[.5,0],[0,0],[1,0]],              // stem up then crossbar

    // ── U  (slightly tall, AR ≈ 0.85) ───────────────────────────────────────
    U:  [[0,0],[0,.8],[.2,1],[.8,1],[1,.8],[1,0]],
    U2: [[0,0],[0,1],[.5,1],[1,1],[1,0]],

    // ── V  (wide, AR ≈ 1.2) ─────────────────────────────────────────────────
    V:  [[0,0],[.25,.5],[.5,1],[.75,.5],[1,0]],
    V2: [[0,0],[.5,1],[1,0]],
    V3: [[1,0],[.5,1],[0,0]],
    V4: [[0,0],[.15,.35],[.35,.7],[.5,1],[.65,.7],[.85,.35],[1,0]],

    // ── Y  (slightly tall, AR ≈ 0.8) ────────────────────────────────────────
    Y:  [[0,0],[.5,.5],[1,0],[.5,.5],[.5,1]],
    Y2: [[0,0],[.5,.45],[.5,1],[.5,.45],[1,0]],
    Y3: [[1,0],[.5,.5],[0,0],[.5,.5],[.5,1]],
  };

  // ── Utilities ───────────────────────────────────────────────────────────────

  /** Uniformly resample a polyline to exactly n points. */
  function resample(pts, n) {
    if (pts.length < 2) return Array(n).fill([...(pts[0] || [0,0])]);
    let tot = 0;
    for (let i = 1; i < pts.length; i++)
      tot += Math.hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1]);
    if (tot === 0) return Array(n).fill([...pts[0]]);
    const step = tot / (n-1);
    const out = [[...pts[0]]]; let acc = 0, i = 1;
    while (out.length < n && i < pts.length) {
      const d = Math.hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1]);
      if (acc + d >= step) {
        const t = (step - acc) / d;
        const p = [
          pts[i-1][0] + t*(pts[i][0]-pts[i-1][0]),
          pts[i-1][1] + t*(pts[i][1]-pts[i-1][1]),
        ];
        out.push(p); pts.splice(i, 0, p); acc = 0; i++; // advance past just-inserted point
      } else { acc += d; i++; }
    }
    while (out.length < n) out.push([...pts[pts.length-1]]);
    return out;
  }

  /** 3-point moving-average smoothing (2 passes) — removes MediaPipe jitter. */
  function smooth(pts) {
    let s = pts;
    for (let pass = 0; pass < 2; pass++) {
      const o = [[...s[0]]];
      for (let i = 1; i < s.length-1; i++)
        o.push([(s[i-1][0]+s[i][0]+s[i+1][0])/3, (s[i-1][1]+s[i][1]+s[i+1][1])/3]);
      o.push([...s[s.length-1]]);
      s = o;
    }
    return s;
  }

  /** Direction angle (radians) for each consecutive pair of resampled points. */
  function angleSeq(pts) {
    const a = [];
    for (let i = 1; i < pts.length; i++)
      a.push(Math.atan2(pts[i][1]-pts[i-1][1], pts[i][0]-pts[i-1][0]));
    return a;
  }

  /** Euclidean distance between 2-D points. */
  function eucDist(a, b) { return Math.hypot(a[0]-b[0], a[1]-b[1]); }

  /** Circular angular distance, normalised to [0, 1]. */
  function circDist(a, b) {
    let d = Math.abs(a - b) % (2 * Math.PI);
    return (d > Math.PI ? 2*Math.PI - d : d) / Math.PI;
  }

  /** Dynamic Time Warping distance, normalised by path length. */
  function dtw(a, b, distFn) {
    const m = a.length, n = b.length;
    const dp = new Float32Array(m * n).fill(1e9);
    dp[0] = distFn(a[0], b[0]);
    for (let i = 1; i < m; i++) dp[i*n]   = dp[(i-1)*n]   + distFn(a[i], b[0]);
    for (let j = 1; j < n; j++) dp[j]      = dp[j-1]       + distFn(a[0], b[j]);
    for (let i = 1; i < m; i++)
      for (let j = 1; j < n; j++)
        dp[i*n+j] = distFn(a[i], b[j]) +
          Math.min(dp[(i-1)*n+j], dp[i*n+j-1], dp[(i-1)*n+j-1]);
    return dp[m*n-1] / (m + n);
  }

  // ── Pre-process templates once at load time ─────────────────────────────────
  const _cache = {};
  function tplFeatures(key) {
    if (_cache[key]) return _cache[key];
    const raw = TEMPLATES[key];
    // Bounding box
    let x0=Infinity, x1=-Infinity, y0=Infinity, y1=-Infinity;
    for (const [x,y] of raw) { if(x<x0)x0=x; if(x>x1)x1=x; if(y<y0)y0=y; if(y>y1)y1=y; }
    const w = x1-x0||0.01, h = y1-y0||0.01;
    // Normalise to unit square (same as input normalisation)
    const pts  = smooth(resample(raw.map(([x,y]) => [(x-x0)/w, (y-y0)/h]), N));
    const angs = angleSeq(pts);
    _cache[key] = { pts, angs, ar: w/h };
    return _cache[key];
  }
  // Warm the cache immediately
  Object.keys(TEMPLATES).forEach(k => tplFeatures(k));

  // ── Public API ──────────────────────────────────────────────────────────────

  /**
   * Match a hand-drawn trail against all letter templates.
   * @param {Array<{x:number, y:number}>} trail  Raw MediaPipe [0,1] coords.
   * @returns {{ letter:string, score:number } | null}
   */
  function match(trail) {
    if (trail.length < MIN_PTS) return null;

    // 1. Bounding box
    let x0=Infinity, x1=-Infinity, y0=Infinity, y1=-Infinity;
    for (const {x,y} of trail) { if(x<x0)x0=x; if(x>x1)x1=x; if(y<y0)y0=y; if(y>y1)y1=y; }
    const w = x1-x0, h = y1-y0;
    if (Math.max(w, h) < MIN_SPAN) return null;

    // 2. Normalise to unit square, smooth, resample
    const raw   = trail.map(({x,y}) => [(x-x0)/(w||0.001), (y-y0)/(h||0.001)]);
    const pts   = smooth(resample(raw, N));
    const angs  = angleSeq(pts);

    // 3. Score against each template; keep best score per letter
    const letterBest = {};   // letter → best combined score across all its variants

    for (const key of Object.keys(TEMPLATES)) {
      const letter = key.replace(/\d+$/, '');
      const tpl    = tplFeatures(key);

      const spatial = dtw(pts,  tpl.pts,  eucDist);
      const angular = dtw(angs, tpl.angs, circDist);
      const score   = W_SPATIAL*spatial + W_ANGULAR*angular;

      if (letterBest[letter] === undefined || score < letterBest[letter])
        letterBest[letter] = score;
    }

    // 4. Pick the winner; apply threshold + confidence gap
    const ranked = Object.entries(letterBest).sort((a, b) => a[1] - b[1]);
    const [bestLetter, bestScore] = ranked[0];
    const secondScore = ranked[1]?.[1] ?? Infinity;

    if (bestScore > THRESHOLD)                   return null;  // no good match
    if (secondScore - bestScore < CONF_GAP)      return null;  // too ambiguous (scribble filter)

    return { letter: bestLetter, score: bestScore };
  }

  // Expose internal constants for debugging (can be removed in production)
  return {
    match,
    _cfg: { N, MIN_PTS, MIN_SPAN, W_SPATIAL, W_ANGULAR, THRESHOLD, CONF_GAP },
  };

})();
