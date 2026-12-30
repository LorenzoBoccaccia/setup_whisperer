# Design: pooled tyre-degradation model (partial pooling / shrinkage)

This is the model the strategy runs on. It covers the *degradation* half of the
strategy model; base-pace estimation and the strategy optimiser are separate and
unaffected.

## Why per-bucket collection cannot converge

The alternative — waiting for a tight frontier fit inside one
`(track, car, compound, wetness, temp)` bucket before trusting degradation —
fails structurally. Three reasons a player never gets there, verified against a
real `records.db` (a Paul Ricard regular with ~7 disjoint buckets, best bucket
16 laps):

1. **`race_stints` upserts one row per tyre age** (best lap per age). Sample
   size is bounded by the longest single stint ever run, not by laps driven —
   and N is discarded at write time, so no confidence statement is possible.
   Best-of-N is an extreme-value statistic; without N it cannot be debiased.
2. **Buckets shatter the data.** Same circuit under four track names, the same
   car under two names (`Ferrari 488 GT3` / `ks_ferrari_488_gt3`), compounds
   named three ways, and a temp-bucket boundary (30 °C) straddled mid-session.
3. **Driver learning confounds the slope.** A few improving (or degrading)
   laps at the tail of one stint set the fitted degradation, which then has
   nothing to do with the tyre.

Temp/wetness bucketing itself is **kept** — softs burn out hot, hards fall off
in the lightest drizzle; conditions genuinely change the physics. The fix is
making buckets cheap to fill, not removing them.

## The model

The fit decouples the two quantities a per-bucket frontier estimates jointly —
they are statistically different animals:

- **Base pace** (ceiling at age 0) is the *player's*, at *this* track/car/
  conditions. Extreme-value, recency-weighted, needs only a handful of clean
  flyers. The frontier machinery already converges fine for this.
- **Degradation slope** is a physical property of tyre × track surface. It is
  visible in *within-stint deltas* — even a mediocre-pace stint reveals it —
  so it pools across every stint, session, and track.

```
lap_time(stint s, age a) = B_s + k_track · g(a · L_km) + ε
```

- `B_s` — **per-stint intercept.** Absorbs driver form, learning, and track
  evolution: learning is monotone across a *session* while tyre age resets
  every *stint*, which makes the two identifiable. A tail of good/bad laps in
  one stint cannot set the slope, because the slope pools all stints.
- `g(·)` — **global degradation shape over tyre-kilometres**, fit
  nonparametrically per compound-class × temp-bucket, pooled over all tracks
  (monotone binned means over tyre-km, PAV). Tyre-km as the x-axis is the
  normalisation that aligns stints across tracks and handles pit stops naturally
  (age resets at the stop). Pooled over everything it has enough data to afford
  a full nonlinear curve — including cliff behaviour a linear k cannot capture.
- `k_track` — **one scalar severity multiplier per (circuit × compound-class).**
  Wear is not equal per km across tracks (abrasiveness, corner energy); this
  scalar is exactly that residual. Reducing the local unknown from a curve to
  one number is the data-efficiency win: it converges in ~10–15 laps instead of
  needing a long structured run per bucket.

  It is fitted per compound-class rather than one scalar per circuit because
  `k` and `g` only enter as a product, and each compound class's `g` carries its
  own arbitrary scale (default shapes are independent engineering guesses;
  fitted shapes are each normalised against their own class pool). A single
  cross-class `k` would mix incompatible scales — soft-shape error would
  masquerade as track severity for the mediums. The cost: each class needs its
  own `MIN_STINTS_FOR_SEVERITY` stints at a circuit before its severity
  localizes, so a first-run compound leans on the cross-track prior even at a
  thoroughly-known track. Sharing one `k` per circuit requires anchoring the
  classes' `g` scales to each other first — an open follow-up.

### Sharing rules

- `g` is per (compound-class × temp-bucket): temperature's effect on wear
  rate lives in the global curve.
- `k_track` is shared across **dry** temp buckets for a compound class:
  abrasiveness is a surface property, not a weather one. Laps straddling a temp
  boundary stop being two starved buckets — both feed the same scalar.
- **Wet is fully separate** (different mechanism): own `g`, own `k`, nothing
  shared but the track identity.

### Blending: precision weighting, no thresholds

No "30 samples → trust local" cliff. Inverse-variance (empirical-Bayes)
shrinkage:

```
k̂ = (k_track/v_t + k_prior/v_g) / (1/v_t + 1/v_g)
```

- `v_t` — variance of the local estimate, from a cluster-by-stint bootstrap
  (`fit_track_severity`). Laps within a stint are autocorrelated; an iid lap
  bootstrap understates severity variance ~2x (pinned by test), so whole stints
  are resampled. `frontier_fit`'s cleaning constants (`DEFAULT_SLOW_TRIM_MADS`,
  `MIN_LAPS_FOR_FIT`) are imported, not duplicated.
- `k_prior = 1.0`, `v_g` — the observed cross-track spread of fitted severity
  multipliers.

No data → prior; abundant data → local; the crossover *emerges* from the noise
level and self-tunes per situation. The optimiser consumes the degradation CI
(upper bound → conservative wear limit) through the same interface as any other
fit — the CI it reads is the posterior's, which is always defined.

### Linearized handoff

`g` is fit nonparametrically, but the strategy optimiser consumes the existing
linear `LapTimeCurve` (`coeff_a`/`coeff_a_high`): the blended posterior curve is
linearized to a seconds-per-lap slope over the observed-plus-projected age
window (`linearized_slope`, 30-lap horizon). Cliff behaviour is captured in the
fit but flattened at the strategy interface; extending `LapTimeCurve` beyond
linear is an open follow-up.

### Cold start

A hardcoded default `g` per compound class (`DEFAULT_SHAPES`) ships as the
ultimate fallback prior, so a fresh install produces a strategy (wide CI) before
the global pool exists. There is **always** a strategy; confidence is a property
of it, not a gate in front of it.

## Storage

1. **`lap_samples`** stores every clean lap: append-only, one row per lap, plain
   INSERT and never upsert, because the pooled model needs N and every
   individual time. Columns cover session id, stint index, canonical track +
   layout, `track_length_m`, canonical car + car-class, raw + canonical compound,
   temp bucket, wetness bucket, tyre age laps, lap time, fuel start/end,
   validity flags, multipliers, provenance (`live` or `seeded`), and timestamp.
   Two indexes serve the two read paths: track lookup for local severity, global
   lookup for the global shape. `store_lap_sample` writes; reads are `lru_cache`d
   and cleared on every store/seed through the `lap_sample_generation` counter.
   `_backfill_lap_sample_stints` re-segments `provenance='live'` rows on the same
   rule the logger applies live (a compound change re-ages the tyres, fuel rising
   opens a group), repairing rows written while every session recorded a single
   stint.
2. **Canonical mappings** in `coaching/canonical.py`: tracks (alias → circuit +
   layout), cars (alias → car + class), compounds (name → compound class).
   Without these, pooling silently doesn't pool.
3. **Track length** stored per canonical layout (needed for the tyre-km axis).
4. `race_stints` keeps its own role (lap boundaries). Its rows are genuine laps
   — a censored best-per-age subset — so the one-shot
   `seed_lap_samples_from_race_stints` migration seeds `lap_samples` with
   `provenance='seeded'` (idempotent, skipped once live rows exist). Seeded rows
   keep `stint_index=0` and are excluded from confidence claims: the cluster
   bootstrap and stint counts are reserved for fully-recorded laps.

## Runtime behaviour

The pit plan is recalculated every lap and the blended `k̂` feeds that loop
through the module-level `PooledDegradationSource`, memoized per session key ×
the database's `lap_samples` write generation. The chain is split by what can
change mid-session: `_global_shape` and `_prior_variance` omit the generation
(only local severity carries it). **No fit runs on the calling thread** — a memo
miss serves the previous model or the cold-start prior while the fit runs on a
background thread; `prewarm(compound)` kicks the fit and reports readiness
without blocking.

`wear_slope` is the adapter boundary between a fitted slope and a planning
input. `degradation_pooling` reports the posterior as fitted, sign included —
thin or noisy laps genuinely fit "tyres get faster with age" — while every
consumer in `pit_planner.py` is defined only for positive wear. The
`LAP_TIME_LINEAR_MIN_SLOPE` floor lives in one function that both the curve
builder and the briefing's `_cumulative_loss` ladder call, so they cannot quote
different wear for one compound. Model-against-model comparisons
(`_snapshot_strategy_slopes`, `_check_degradation_drift`) read the posterior raw:
flooring a drift reference would compare a clamp against a clamp.

Hysteresis against flapping: a relative slope drift above
`DEGRADATION_DRIFT_THRESHOLD` (25%) against the snapshot stashed at the last
strategy adoption, sustained for `DEGRADATION_DRIFT_CONFIRM_LAPS` (2)
consecutive laps, triggers a candidate rebuild. It is adopted only when the next
pit moves by at least `DEGRADATION_REPLAN_MIN_PIT_MOVE_LAPS` (2) laps or the
stop count changes; otherwise the counter resets and the snapshot rebases to the
new slope. Adoption is silent either way: the driver hears the box call the new
plan produces, not the adoption.

What the driver hears is not this model's decision: the announcement rules —
silent adoption, hysteresis against flapping, and pre-session rather than
mid-session coverage guidance — are recorded in `choices.md` and are not restated
here. The only constraint this model places on them is that **a slope change is
not an announceable event**. `k̂` moving is not news; the pit lap moving is, and
it reaches the driver through the normal box call.

Collection UX threshold is not a model gate. The blend itself stays
threshold-free; the *guidance* state `SATISFIED` (practice coach goes quiet) is
declared at blended `local_weight ≥ 0.7` (`COLLECTION_LOCAL_WEIGHT_TARGET`) with
at least `MIN_STINTS_FOR_SEVERITY` local stints. `COLLECTING` speaks no
value-of-data narration: coverage is assessed every lap because the strategy
reads it, but the only line it produces is the compound-switch call ("X is
covered. Switch to Y next"), which carries a deadline. The rest of the coverage
story is delivered by the pre-session briefing instead — see `choices.md`.

`app.py` (the offline Flask dashboard) stays on the legacy path
(`degradation_source=None`, which keeps its "Strategy unavailable" gates);
always-a-strategy is a property of the live planner alone. The cold-start
`DEFAULT_SHAPES` priors make that true from a fresh install's first clean lap.

## Out of scope

Fuel correction (`extract_clean_laps`), MAD slow-lap trimming, the strategy
optimiser, box-call windows, fuel-deviation warnings, and serviced-stop detection
are all independent of this model.
