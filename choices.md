# Design choices

Why the design is the way it is. Living record — not a changelog.

## Tyre degradation: pooled model replaces per-bucket collection

The per-bucket "collect until the frontier CI is tight" approach is abandoned
for degradation — it structurally cannot converge (best-per-age upsert discards
N, buckets shatter data, learning confounds the slope). The replacement is
partial pooling: per-stint intercepts, a global degradation shape over
tyre-kilometres per compound-class × temp-bucket, a single per-track severity
scalar per compound-class shared across dry temp buckets (wet fully separate),
blended with the global prior by inverse variance (no sample-count thresholds).
Temp/wetness bucketing itself stays — conditions genuinely change the physics.
There is always a strategy; confidence is a property of it, not a gate. It
requires storing every clean lap plus canonical track/car/compound mappings and
track length. Estimate-driven mid-race plan changes are adopted SILENTLY, gated
on the plan actually changing, with hysteresis against flapping: what changed
for the driver is *when they stop*, and that reaches them as a box call on the
lap it becomes an action. Full design: `design_degradation_pooling.md`.

## Pit planner: while the player is driving, speak instructions only

**If the strategy isn't changing, the player doesn't need to know. If the player
needs to change something, the player needs to know.** Nothing that is merely true
about the model, the data or the plan is spoken to someone on a flying lap.

On the grid the fuel-and-tyre load stays a full instruction — it is the setup the
player acts on. Once the player is out on track:

- **A stop is still required** → a brief heads-up that a stop is coming. The exact
  fuel/tyres to take are delivered by the box / pit-entry calls near the stop.
- **No stop needed** (fuel reaches the finish on the current tyres) → say nothing,
  except refresh the **fuel-saving target** when — and only when — it differs from
  the last one called.

A recomputed strategy — triggered by a weather change or a mid-race join/replan —
must not blurt a grid-style "carry this much fuel" recap at a player who is already
circulating on the right tyres with the fuel to finish. That is noise.

What is not spoken:

- **Any "reviewing the strategy, please stand by" line, in either place it could
  sit.** Neither the degradation-drift review nor the deepest fuel-deviation tier
  (>15% below plan) announces itself, because neither tells the driver to do
  anything — and on the fuel path that would be the one tier of four that didn't,
  leaving the driver furthest behind on fuel with the least useful message. Drift
  adoption is silent: what changes is *when they stop*, and that reaches them as a
  box call on the lap it becomes an action. The >15% fuel tier gives a
  lift-and-coast plan like the other three.
- **Model-coverage narration during practice** ("no data on Soft yet", "working
  from baseline estimates", "the model is leaning on other tracks", "building X
  data, N clean laps so far"). This is data-collection status, delivered mid-stint,
  when the driver is already doing the only thing that would fix it. The same
  information belongs in the **pre-practice briefing** — a sized plan they can accept
  before the session ("8 laps on Medium to seed the model, then 5 on Soft") instead
  of a status report they can't use. Coverage is still assessed on every lap; it is
  only the speech that has no place mid-session.

What stays, because each is an instruction with a deadline:

- **Lift-and-coast / fuel-saving changes.** All four deviation tiers, and the
  fuel-saving target refresh when — and only when — the target actually moved.
  These the player must implement immediately.
- **"Box in two laps" and "box this lap."**
- **"X is covered. Switch to Y next — it still needs a long run."** The one piece of
  data-collection talk that survives, and only when *both* halves are true: this
  tyre is done *and* another compound still isn't. It has a deadline (the rest of
  the session) and it is only knowable once the current run has earned its
  coverage, so the pre-session briefing can't deliver it. A covered compound with
  no under-covered alternative says nothing at all.
- **"Conditions changed. Box for wet/dry tyres."**

## Pit planner: the box-this-lap call carries the service

"Box box this lap" is followed by what the crew is about to do: **change tyres
/ stay on these tyres**, and **load X liters, to Y** (or "no fuel"). The lap before
the driver reaches the lane is the last moment they can correct the pit screen, and
without the reminder they arrive having to trust that whatever is dialled in matches
the plan.

- **"Box in two laps" stays bare.** Two laps out, a service list is forgotten before
  the lane; the only decision at that range is when to come in.
- The fuel is sized **at the stop**, not at the call — a lap's burn still comes off
  the tank before the car arrives, so differencing against the current level would
  under-fuel every stop by a full lap. Arrival fuel is rounded down and the target
  rounded up, so rounding error asks for slightly too much rather than too little.
- All of it is **one** `speak()` string. The voice queue is a plain FIFO that
  re-queues a busy message to the back, so a split message can reach the driver
  after they have already left the lane.
- When the plan can't describe the stop (the sim isn't reporting fuel, or no stint
  follows), the bare call still goes out. The deadline is the half the driver can't
  reconstruct; a guessed litre figure at that moment would be worse than silence.

## Qualifying advice rests on three constants this repo cannot measure

The qualifying briefing ships with three numbers that are **declared assumptions**,
labelled as such in `strategy_config.py`; revising them after a real qualifying
session is expected:

- `QUALI_OUT_LAP_TIME_FRACTION = 1.35` and `QUALI_IN_LAP_TIME_FRACTION = 1.20` — the out- and in-lap
  as a fraction of a flying lap. **Structurally unmeasurable here**: out-laps are never persisted
  (the stint logger returns before both storage writes when the lap starts in the pits), every
  surviving pit lap is filtered out of every model, and the pit-lane distance field exists in the
  sim's header but not in the struct the connector reads. They are fractions rather than added
  seconds because a fixed 25 s penalty is a rounding error on a 210 s Le Mans lap and a third of a
  lap at a kart track.
- `QUALI_TYRE_WARMUP_PENALTY_SECONDS = 0.60` — **the load-bearing one.** Because fuel is sized to
  the run, every run's last flying lap ends at the same residual fuel, so the burn-off refund cannot
  justify a longer run: with no warm-up term the model collapses to "one flying lap, minimum fuel,
  always", which contradicts the whole feature. This constant is the only reason the plan ever says
  to run more than one flying lap, and it is the *only* qualifying rule in the tree — no second,
  fixed-lap-count wording exists to disagree with it, so nothing else in the codebase will notice if
  the number is wrong.

Accepted consequence: under this model the answer is almost always "two flying laps". Degradation
mostly selects the *mode* (multiple attempts vs running to the flag) rather than the lap count.

Also accepted, and not modelled at all: `PIT_STOP_LANE_SECONDS` is one global figure (55 s), so the
multi-attempt-vs-run-to-finish decision is sized off the same pit-lane time at every circuit; and
there is no track-evolution or traffic signal in this repo, so the briefing says what to carry and
how long to run but nothing about **when to go out** — which in real qualifying usually matters
more.

## A race plan fuels for two laps it never races

The race distance is not the distance driven on the tank. The **formation lap** is driven before the
flag and the **return to the box** after it, and neither appears in any lap count, so a plan sized on
racing laps alone sends the driver out with nothing: nine laps at Spa need 38.91 L and the call was
39 L — 142 m of margin, and dry before the car is parked.

The allowance is **two laps, priced at half the racing burn** (`CONTINGENCY_LAP_FUEL_FRACTION`).
Two laps because that is one formation and one return. Deliberately *not* a fixed litre reserve: a
flat number is a rounding error at Le Mans and a whole stint at a kart track.

**Unlike the qualifying fractions above, this one is anchored to a measurement.** A deliberately slow
lap and a racing lap on the same car, tyre and circuit (Paul Ricard 1A-V2-Short, Lexus RC F LMGT3):

| | time | mean speed | fuel |
|---|---|---|---|
| racing | 108.5 s | 47.3 m/s | 3.162 L |
| slow | 159.6 s | 32.3 m/s | 1.467 L |

The slow lap cost **46% of the racing lap**, and the pair puts lap fuel at **v_avg^2.006** — within
0.23% of a square law, i.e. lap fuel is essentially all aerodynamic work. (It holds for whole laps,
not just steady cruising, because the engine's work goes into drag losses *plus* energy dumped into
the brakes and both scale as v².)

Half, not the theoretical floor, is the deliberate part. That same square law says a formation lap
crawling at a third of racing top speed costs nearer 28% — but formation speed is a property of the
**series and the sim**, not of the car (LMU forms up around 60 km/h, ACC nearer 120), and nothing
this repo reads exposes it. Half covers the exuberant end of that range, where a driver treats the
out-lap and in-lap as laps. A third only covers the crawl, and being wrong in that direction means
running dry.

Not modelled, and accepted: the fuel-weight cost of carrying it. At Spa the allowance is ~5 L, which
`FUEL_LAP_TIME_PENALTY_PER_LITER` prices at under 5 ms across a 9-lap race.

Which laps are owed is a property of where the driver is, not of the plan: on the grid both are ahead
(`GRID_CONTINGENCY`), and once the race is under way only the return to the box is
(`IN_RACE_CONTINGENCY`) — re-claiming the formation lap mid-race would haul its fuel to the finish,
and dropping the contingency entirely would re-open the same bug on the last stint of a multi-stop
race. The two are separate fields rather than one total because they are burned at opposite ends and
therefore out of different stints.

Accepted consequence: the contingency covers two *slow* laps, not an extra *racing* lap. A safety car
that stretches a timed race past its estimated lap count is not covered by it.

## Tyre degradation is pooled; the fuel curve is not

The two models are shaped by how much data each needs to say anything.

**Degradation is data-hungry.** A slope is buried under driver noise, fuel burn-off and learning, so a
single stint at one circuit identifies almost nothing. That is why it gets the whole pooled apparatus
— a global shape, a per-track severity scalar, and empirical-Bayes shrinkage toward a cross-track
prior. The pooling is not a nicety; without it there is no answer at all on a first visit.

**Fuel converges in a handful of laps.** Fuel flow against speed is a strong, low-noise signal, so one
clean lap already fits it. It therefore reads **track- and car-specific data only and is never
pooled.** Transferring it across tracks would be actively wrong: the curve is set by the engine *and
by the aero the car is running*, and aero is a per-circuit setup choice. Two circuits are related
enough to be suggestive and not enough to be accurate — the same relationship tyres have, which is
exactly why tyres need the calibration and fuel does not.

The consequence is that the fuel-rate model is fitted from the **clean lap store**
(`lap_buckets.player_payload`, the player's best lap per condition bucket, already maintained for pit
planning) rather than from the laps that happen to have just been driven. The store is ranked by lap
time, so it hands over a racing-pace lap that spans the speeds every consumer asks about. A window
ranked by *recency* cannot: an in-lap, a cool-down lap or a session spent learning a circuit
displaces nothing, and the curve ends up fitted over a speed range the car never races in.

## Wetness: recommendation reads the raw percent, storage keeps the bucket

The wetness bucket that keys storage and pooling has a 0–33% floor, so a track at 25–30% — visibly
damp, the "slight drizzle" case — reads as bone dry to every consumer. Tyre *recommendation* is
therefore split off from storage bucketing and reads the raw `track_wetness_percent`:

- **15–50% is the "test both" band** — slicks and wets are both admissible and practice is asked to
  run both. Below 15% the wet patches are off the line and a wet tyre would grain within a lap.
- The **upper** edge is not a judgement call: it is the top of wetness bucket 1, so the percent path
  and the bucket path agree exactly at every bucket boundary. A test pins them in lockstep, so
  editing the bucket table without editing the band fails loudly.
- When a producer has no raw reading the gate falls back to the bucket alone. That is a documented
  lower-information path, not a silent failure.

Open question: whether LMU populates `mAvgPathWetness` meaningfully *while the car sits in the
garage* is unchecked. If it reads a flat 0 pre-session, the sub-34% band degrades to bucket
behaviour in pre-session stages and only works once the session is running.

## Pre-session briefings are voice-only

The practice and qualifying briefings are spoken and appear nowhere on screen. The overlay's
strategy strip cannot carry them: `current_strategy` is deliberately `None` outside race sessions
(building one in practice produces phantom "pit in N laps" forecasts and box calls on a clean quali
run), the strip's data channel raises on anything that is not a `RaceStrategy`, and it is a
single-line auto-compacting bar that could not hold a multi-line briefing anyway. Putting a briefing
on screen would need a new method on the data delegate and its Null implementation, a new render
parameter, and a layout decision. Deferred, not rejected.

## No pre stage means the start of the phase IS the setup moment

A briefing and a grid load are startup messages, and the pre stage is their natural home — but not
every session has one. Classic AC reports no pre stage at all (its connector says outright that no
consumer may depend on PRE_RACE being visited), and a driver who joins a session already under way
never had one either. Where there was no pre stage, the message is given at the beginning of the
phase instead.

Two things follow.

"At the start" is ONE predicate, `_at_session_start(player)`, and every consumer asks it rather than
re-deriving its own answer — the grid-vs-replan branch, the plan's anchor, the no-data grid line and
the multiplier re-arm. Four consumers each asking the stage separately can disagree, and every
disagreement produces the same class of bug: a fuel load read to someone already circulating, or a
driver on a grid told nothing at all. Three things beyond "no pre stage" have to hold, and each is
an observed failure rather than a hypothetical: a player must be present (a running session with no
telemetry is not evidence of a grid — the async race-length re-emit builds the plan with
`player=None`); the driver must not have run any of it; and the session's own clock must be near its
start, which is the only thing separating an AC grid from an AC driver who joined mid-race and has
not yet crossed the line, since AC reports lap 1 for both.

On a LAP-limited session that last test cannot work, and the tie is resolved toward the grid
deliberately: `session_progress` there IS the player's own lap number under another name, so it adds
nothing, and no other signal in the repo separates the two. The tie only arises on a sim reporting no
pre stage (a real LMU or ACC grid is a PRE stage), and resolving it the other way would cost the
instruction on every AC lap race — the common case — to spare a rare joiner one spoken fuel load,
which their first completed lap then settles. The rarer noise is the cheaper mistake.

The RACE plan is anchored on whether the DRIVER has run any of this session, not on the stage.
Keying it on the pre stage makes the opening lap look like a mid-race join on every sim without a
pre-race stage: the planner builds a replan from the fuel already in the car while the driver sits
on the grid, raises outright when no compound has been published yet, and — if it gets that far —
reads them the "a stop is coming" heads-up instead of the fuel and tyre instruction. A driver is in
progress once they have completed a lap under our observation, or their lap number is already past
the first. The same fact chooses the plan and the words for it, so the two cannot disagree.

The practice and qualifying briefing fallback is a STARTUP WINDOW, not a standing permission. It
closes once the driver is circulating, whatever it did or did not manage to say. Unbounded, its own
escape hatches become the narration the discipline forbids: a driver who joins with no usable
history hears the placeholder, runs the laps that fill the model, and is then read a full run plan
on a flying lap. The bound is the driver's own laps rather than the session clock, because a session
an hour old is still minute one for someone who just joined it.

No player telemetry in a RUNNING session means "cannot judge yet", never "not the start". The plan
is still built and published — plenty of callers legitimately build one without a frame — but the
WORDS wait, and the single-shot latch waits with them. Answering "not the start" anyway anchors the
plan as a grid plan while announcing it with the mid-race recap, spends the one shot, and leaves the
driver on a no-pre-stage grid never hearing the fuel and tyre load at all: whichever of the two
dispatch loops arrives first would decide what they hear.

The startup window's lap grace differs BY DISCIPLINE, because the justification is qualifying's
alone: its per-lap hook is the intended delivery point, and "run two flying laps then box" is
actionable at the end of an out lap. Practice gets no grace — it goes quiet the moment a lap is
behind the driver.

Practice deliberately gets NO per-lap briefing trigger, unlike qualifying. A qualifying plan is an
instruction acted on at the next stop; a practice plan is coverage talk, and that must never reach a
driver who is driving. The accepted cost is that a practice session whose pooled fit lands after its
last session event gets no briefing at all — silence is the right side to fail on.

## Guidance is re-armed by its key, never by clearing the dedup

Every briefing key carries the weather buckets, so a conditions change re-arms the message by
changing its key: advice for a dry track is keyed differently from advice for a wet one and is
spoken again on its own.

Clearing the dedup store on a weather event as well re-arms on events that changed no decision — and
the connectors emit one of those on entry. The initial weather set arrives milliseconds after the
session change carrying the buckets the session already had, so the briefing just spoken is repeated
verbatim.

The general rule: **re-arm on the answer changing, not on an input being touched.** A key derived
from what the message actually depends on does that by construction; a clear driven by an event does
not, because the event fires whether or not the answer moved.

## A conditions box call is discharged by a decisive reading, not a compound change

The mid-race "your tyres are now wrong" call is the one message the weather owns outright, so when
it stops being outstanding decides whether a driver on the wrong rubber hears anything at all. Both
obvious discharge rules fail, in opposite directions.

Keying the discharge on the driver actually CHANGING tyres silences the driver who ignored the call:
wet, dry, wet again on unchanged slicks collides with the first call's own key and the second is
swallowed. That is exactly backwards — the driver who did not act is the one who still needs telling.

Discharging on mere admissibility fails the other way. The damp band admits slicks and wets at once,
and the raw wetness percent is refreshed every tick but only sampled when a bucket moves, so a
percent drifting across a band edge inside one bucket makes the wrong tyre momentarily "fine" with
no observable cause — and the next temperature-bucket move then re-speaks a byte-identical call.

So the call is discharged when the fitted tyre is right under a DECISIVE reading: the conditions must
name a single tyre family. The ambiguous band is precisely the state in which we do not know enough
to say the instruction was answered, so it discharges nothing. However the tyre came to be right —
the driver boxed, or the weather resolved back under them — the instruction is done, and a later
swing back is heard as new.

## A spent lap session is silent, and that is not the same as an unknown one

Briefings size a lap-limited session by converting its REMAINDER to seconds, and that remainder
legitimately reaches zero. Both "no laps left" and "length not known yet" stop the briefing, but they
are different facts and collapsing them fails in each direction: fed to the planner, a zero budget
raises out of the session hook and kills the process; treated as merely unknown, the driver gets the
unsized "quickest tyre is X" fallback about running they can no longer do.

The session-spent check therefore lives above the dispatcher rather than inside the seconds helper —
"none left" and "no idea" are the same answer to "how many seconds" and different answers to "should
we speak".

The lap progress every connector publishes is a 1-BASED CURRENT LAP, not a count of completed laps.
The lap being driven is already inside it, so it is added back: a driver starting lap 1 of 40 has
forty laps left, and the final lap has one.

## Pit planner: a pit-lane visit is only a stop if the car was serviced

Reacting to the raw in-pit flag treats a drive-through, an aborted stop, or a spin that trips the
sim's in-pit flag near the pits as a completed pit stop. A spin at the start/finish line is the
sharpest case: the flag flickers on and back off, which reads as an entry immediately followed by an
exit, with no refuel and no tyre change in between. That phantom stop rewrites the strategy and then
cascades into nonsense for the rest of the race — a premature fuel-load call on entry, box calls for
a stop that never comes, and spurious fuel alerts once the mismatched plan makes real fuel look
wildly off.

The planner therefore confirms service before reacting: pit entry only records fuel and tyre age;
pit exit acts only if fuel actually rose or tyres were actually changed. An unserviced transit
leaves the strategy untouched.

This is deliberately narrow — it does **not** weaken the correct behavior of revalidating "can I
still reach the finish?" by rebuilding a fresh strategy from where the car is now. That validation
stays; it is just anchored to real stops instead of firing on a flag flicker.

## TTS: VoxRT Linnet 35M

Linnet gives clear calls at race pace with a small local model on a few CPU threads.
VoxRT publishes the engine, weights, tokenizer and both synthetic voices under Apache-2.0. The
training-data caveat is in [the notices](THIRD-PARTY-NOTICES.md). The default voice is
`linnet-en-m1`.

- Leave Linnet's normaliser on. Switching it off makes the same calls sound worse. The app still
  lowercases ALL-CAPS words and spells out lap times in `M:SS.mmm` form so the coach reads the
  seconds and fractional digits as a lap time.
- Synthesise the whole utterance in one pass. Splitting at numbers breaks the rhythm of the call.
  Cache the resulting WAV for repeats.
- `linnet-tts` is the app's TTS runtime; it replaces `piper-plus`, `nltk` and separate corpus
  downloads.

## The overlay's on/off switch belongs to the connector, not to the pit flag

The delta overlay does not key on `TelemetrySession.player_in_pit`. On the sims that have pit lanes
that made "in pit" carry two unrelated jobs: the pit truth the strategy consumers read, and the
overlay's visibility switch. A connector that wanted the overlay down then had one lever, and it was
the wrong one — on a sim with no pit lane at all (BeamNG) the only way to hide the overlay in the
states where a lap delta means nothing was to report a pit state the game does not have, and that
fake then reached everything that meant pits literally.

Visibility is its own field: `TelemetrySession.show_overlay`, decided per connector, with no second
meaning to corrupt. `in_pit` is a pit reading and lives on the telemetry frames, where the pit-aware
consumers already read it.

The split is by generality, not by layer. The overlay keeps the checks that are the same on every
sim — session running, session/track/lap data present — so no connector has to restate them; the
connector answers only the question that no shared signal can, "is this game state one where a lap
delta means anything". AC, ACC and LMU all answer it with `not player_in_pit`, and that is a
per-connector choice each states for itself rather than a default they inherit. BeamNG answers it
from its own racing/unpaused/live-frame state.

It defaults to hidden. A connector that never states an answer gets no overlay, which is the
visible, greppable failure; the alternative default shows a delta graph over a garage screen and
looks like a rendering bug.

## Collision warnings are held back where the cars cannot touch

LMU runs private practice and private qualifying, where the other cars are on the timing board and
not on the player's track. A hazard ahead, a car alongside or a car closing from behind is then
nothing to warn about, and a rejoin "Hold, hold!" for traffic that cannot hit the player is noise.

So the session states it: `TelemetrySession.cars_collide`, decided per connector like
`show_overlay`. `SolidCarsGate` is the one place that acts on it: `TrafficCoach`, `AwarenessCoach`
and `RejoinHelper` sit behind it, it withholds the hooks that carry the cars on track, and pace,
strategy, track limits and briefings are untouched. The session hooks still reach the members, so
they are in step the moment the cars are solid again.

What each sim publishes, from searching every interface it has:

- **LMU** states it in its session settings, served by the REST server
  (`GET /rest/sessions`): `SESSSET_private_prac` (Off 0, On 1) and `SESSSET_private_qual`
  (Off 0, On 1, Default 2). Shared memory has no such field (`rF2ScoringInfo`,
  `rF2VehicleScoring`). Read live in an online qualifying with 30 human drivers:
  `SESSSET_private_qual` 1 ("On"), `SESSSET_private_prac` 0 ("Off"). TinyPedal reads the
  same setting to hide its radar in private qualifying. Default is taken as private,
  because the game's default for qualifying is private (players report the AI cars
  invisible on track with it) and irdashies treats every non-zero value as private.
  A race has no such setting and is always solid.
- **ACC** has no switch: not in the graphics, physics or static pages, not in the
  broadcasting stream (`RealtimeUpdate`, `RealtimeCarUpdate`, entry list, track data), and
  not in the documented server `settings.json` fields or the server patch notes;
  TinyPedal's ACC reader has no private-qualifying signal either. ACC states solid as a
  constant, so ghost sessions are not detected on ACC.
- **AC** and **BeamNG** have no ghost session and state solid as a constant.

The cars' positions are not used to infer a ghost session: cars overlap without contact in
the pit boxes and garages, so an overlap cannot tell a ghost session apart from a solid one.
LMU with REST off or not yet answered states solid and logs that ghost sessions cannot be
detected while REST is off.

The default is solid. A connector that states nothing must not silence the collision
warnings, because that failure is invisible, while a warning spoken in a ghost session
is heard and fixed. This is the opposite of `show_overlay`, whose default is the visible
failure for the same reason.

## Overlay hides when the session ends, not at the checkered flag

The overlay shows only while the session status is running or checkered, with the connector's
`show_overlay` verdict and a current lap in place. When the session reaches `NO_SESSION` the UI
collapses to IDLE: the delta overlay hides and the coaches fall silent. The sim keeps streaming
post-session frames (results screen, parc fermé) with the player car still reading as "on track", so
without this the overlay lingers over the results screen.

`CHECKERED` is deliberately **not** terminal here. Under the checkered flag the player is still
completing / cooling-down a lap where the delta graph is still useful; it hides on its own when they
enter the pits (or when the connector's `show_overlay` goes false). Hiding at CHECKERED would pull
the overlay mid-lap on the final flying lap.

## Coaches read proximity from the driver index, not private tracked-object stores

The driver registry (index) is the single, cached, well-maintained source of which cars are near the
player. Coaches query it fresh each frame for who is close; they must **not** keep their own maps of
tracked driver objects across frames. The only per-driver state a coach persists is an **id-keyed
debounce record** — which callouts it has already made — so it does not repeat itself.

A private per-driver store outlives the registry, and that gap is fatal: a car that crashes, is
announced as a hazard, and then disconnects mid-overtake leaves the registry while lingering in a
coach's own map, which would even hold a live telemetry reference. The next prune looks it up, finds
nothing, and raises — killing the process under the fail-fast policy.

The rule that prevents the whole class of bug: an id the registry no longer knows is, by definition,
no longer a car on track — so the coach simply forgets its debounce entry. A disconnect is a normal
event, not an error. There is deliberately **no** disconnection callback for coaches to hook:
dispersed per-coach cleanup is the thing being avoided, not added to.

## Traffic calls describe the whole road ahead, and are corrected when it moves

A crash callout is guidance the driver commits to at speed, so it is only as good as its last update.
Two rules follow.

**The plan is rebuilt every frame and re-spoken whenever it changes.** Silence means "nothing about
the road ahead has changed", never "we already spoke". A hazard that moves or changes lane earns
"No, left!". The correction is flagged urgent and skips the repeat cooldowns — a car swinging back
across the road inside ten seconds is precisely when the correction matters, and suppressing it as a
repeat would hold the driver on the closed side. Only the spacing cooldown survives, because two
calls talking over each other inform nobody.

**Cars are grouped into incidents by how far apart the driver meets them.** Under a second apart is
one incident and the left / right / blocked rules resolve it as a whole; a second or more apart makes
them separate incidents, announced in sequence — "Go right then left" — so it is clear which side
belongs to which car. Grouping is single-linkage on the gap between consecutive cars, so a
chain-reaction pile-up stays one incident however long it is.

In both the plan and its correction, "stay" marks an incident that needs no movement because the
previous one already put the car on that side: "No left then stay left". It is positional — what to
do relative to where the last instruction leaves you — not a diff against the previous announcement,
because that is how a driver hears a sequence.

Two supporting details. A car's side lane is held until it clears the threshold by a metre:
re-evaluating every frame means a car parked on the boundary would otherwise flicker, flip the
recommended lane with it, and talk over the driver every couple of seconds. And a newly blocked road
is never announced as "No brake!" — one dropped comma from meaning its opposite — it reverts to the
plain imperative while staying urgent.

The per-incident record holds driver **ids** and the lane called, never driver objects, and incidents
are matched across frames by shared ids, so a car joining or leaving a pile-up keeps it the same
incident. Both respect the id-keyed-debounce-only rule above.

## Delta bars: an interpolated base, a compressed scale, and the lap's own range

The reference the bars measure against is stored one value per ten-metre segment. Read by index it
is a staircase: inside a segment the player's clock runs while the reference's is held, so the delta
ramps and then snaps back at every boundary — on a slow corner that sawtooth is nearly half a
second, which is larger than anything the driver is trying to read. A segment's value is the average
over the samples it holds, so it belongs at the segment's **midpoint**, and the base is read as a
straight line between midpoints. Away from the lap's first and last half segment that takes the
artefact from ~380 ms to ~20 ms, and the speed base from ~7 km/h to ~0.6 km/h.

The bars are fed the **frame's own** speed and delta rather than the segment accumulators — those
restart every ten metres and would step at each boundary however smooth the base is — then
low-pass filtered with a fixed time constant, so the smoothing is the same whatever rate frames
arrive at. This is the bars only: the graphs keep reading the accumulators.

Both bars are scaled to the lap rather than to a constant, and read **logarithmically**:
proportional below a knee (0.05 s, 1 km/h), compressed above it. Full deflection is **half a
reference lap** for time and the **fastest the car has been seen going** for speed. Those ends are
deliberately unreachable — a bar that pegs tells the driver nothing, and the compression means the
tenths and the odd km/h that actually separate two laps get most of the width anyway: a tenth is
0.2% of a 46-second span but 16% of the bar. Graduation ticks are drawn over the fill, because a
compressed scale cannot be read without them.

## The sector report accounts for the whole lap, and its deltas add up

A copy-lap report is only readable if its numbers can be checked against each other. These are the
rules:

- **Segmentation belongs to the reference.** It is fixed per reference lap, defined in lap
  distance, and reused unchanged for every player lap against that reference. The segment count
  never changes with the player lap.
- **Segments cover `[0, L)` with no gaps.** The segment holding the start/finish line is timed as
  the end of the lap joined to its start: `(lapTime − t(start)) + t(end)`, using that lap's own lap
  time. No distance is dropped silently.
- **Sum invariant.** `|Σ segment Δ − lap Δ| ≤ 5 ms`. A violation is an error, not a footnote. No
  segment delta can exceed a lap. Phase transition times fall between 0 and the phase's duration,
  in order.
- **Minimum speed prints both laps**, never the reference's value alone.
- **Regression tests** use a synthetic lap pair whose corner straddles the line.

## The copy report's chassis channels are live-only, summarised, and read at the wheel

- **G-force, front wheel angle and yaw rate serve Copy Last Lap / Copy Fast Lap only.** They are
  captured for the player's lap and never written to the database, so a lap restored from it
  reports without them.
- **Yaw gain flags grip anomalies.** The report carries the car's yaw rate and yaw gain, yaw rate
  over speed times the front wheels' angle, so a car that stops rotating as its wheels ask, or
  rotates past them, shows up.
- **The report defines what it prints, and only that.** A legend in its header says what each
  figure is, its unit and which way + points, because the model reading it has nothing else to go
  on. It gives no reference values or thresholds: one car's numbers do not hold for another.
- **ABS and TC activation is reported per sector.** Each sector gives, for each aid, the share of
  its length and the seconds the aid intervened, and the lowest and highest speed it intervened at.
- **No wheel load.** ACC does not publish it, and the channels are the ones every sim has.
- **A missing ride height is stood in for by suspension travel, and says so.** ACC publishes no ride
  height, so its rake and heave come from each axle's suspension travel. Wheel load is never stood
  in for.
- **They stand without the reference lap**, which carries no such data from other cars.
- **Each is summarised per phase** as average, variance and normalized total variation, like the
  other per-wheel figures. The report never carries the trace itself.
- **Steering is read at the wheel, not at the steering input.** Steering ratio and lock change with
  every car and setup, so the input says nothing comparable.
- **AC keeps its estimated slip angle.** The per-wheel slip angle on AC's UDP stream is not
  adopted until it is shown to be the same quantity the other sims report.

## Aero load is recorded to fit a car model, and the report speaks of it only as stalls over a mapped regime

- **Front and rear downforce are a telemetry channel** on every sim that publishes them.
- **`--record` keeps every lap the player completes, from every sim, with every channel.** The
  recordings are the data a generic car model is fitted from.
- **The car model is generic.** It has to hold for any car, not for GT3s: an axle may carry lift,
  as the rear of many older cars does, so nothing may assume downforce is positive.
- **The car's aero is estimated on every sim, each the way its telemetry allows.**
  Where the sim publishes a load per corner it is read from the loads: AC's tyre load and LMU's
  suspension force go through one formula, so AC - whose own aero the logger records - validates it
  for LMU. ACC publishes no load, so a stall there is assumed where either axle's suspension travel
  passes a fixed mark for the car's class (GT3, GT4; best-effort guesses), and that is declared as a
  quirk. BeamNG models no floor aero and gets no estimate. The per-corner load is held for the copy
  report and recordings, never stored in the lap database.
- **The estimate is computed when the lap is copied**, from that lap alone: setups change between
  laps, so nothing carries over. The loads are read relative to the lap's own typical, never as
  calibrated forces.
- **Only the whole car's aero is read, not how it splits between the axles.** Braking and
  accelerating shift load between the axles in step with the pitch the aero answers to, so within
  one lap a loss on one axle and a shift of weight look the same; the split missed stalls met only
  under braking and flagged ones that were not there. The whole car's load carries no shift. Fewer
  false stalls and a truer figure come first. The whole car's figure nets the axles: a front stall
  with the rear gaining shows only the net.
- **No car data is needed.** Shifting weight moves load between the axles and creates none where
  the loads are the whole contact force, so the car's load is fitted without it. A suspension force
  is not the whole contact force - the links carry part of what braking shifts - so where the sim
  publishes that, the fit keeps the shift, measured from the lap: what the tyres push, the speed's
  change plus gravity's pull on a climbing road.
- **The vertical g is read along the road, with the body's pitch measured, never fitted.** Every
  sim reads it along the body's up axis, which leans forward as the nose dives under braking, so the
  deceleration reads as less weight and a stall met only braking hides; each sim's pitch angle, less
  the path's slope, puts the lean back. A fitted lean would soak up the stall it is there to show.
- **The aero is a map, fitted with the mechanics.** The objective is the car's aero over front ride
  height and platform pitch (rake), built from the lap's clean stretches, and every moment the car
  spends where that map stalls marked as a stall, noisy or not. The effort goes into building the map
  reliably, not into thresholding frames. The mechanical terms and the map are fitted in one solve,
  since fitting the aero as one number lets the weight term soak up a loss that comes only at some
  speeds.
- **A stall is a loss that matters to the driver, as a share of the car's whole load.** The air
  taking more than 2% of the car's load (its weight plus its normal downforce) off it against its
  normal, clear of the map's noise - a downforce car losing downforce or a lift car (an old TT)
  gaining lift. The whole load, not the downforce alone, so a car with next to no aero never reads
  as stalling. No stall anywhere on the map is a good setup, not an error.
- **An axle in the air is reported as off the ground, never as a loss of downforce.** A car jumping
  is out of any regime the model describes; its load zeroing says so - `Front Axle Off The Ground:
  0.78 s` in that sector - and no aero is read while an axle is in the air.
- **The copy report never prints the loads.** From loads it prints, per sector, how long the car
  spent in its stall regime and the most of its normal downforce it lost there - `Aero loss: for 1.8s
  the car was losing up to 7% of its downforce` - counted above 100 km/h wherever the car went there,
  kerbs and bumps included; the map itself is built only from the stretches without kerbs or bumps.
  On ACC: `Aero loss: for 1.8s the car rode past its stall marks`. The legend says how this lap's sim
  estimated it.
- **The analytical model is chosen from the recorded data**, and checked against Assetto Corsa's
  own aero load, logged by a separate CSP app (`tools/aero_logger`) that is installed by hand for a
  calibration run. The Setup Whisperer app and the default app path stay as they are. The Ferrari 499P is a
  mod, and its sessions are left out of that check.

## Only whole laps are stored, and stored LMU lap times are cleaned

**A lap is accepted only if it was recorded from the line to the line as one lap.** That rules out
laps joined midway, two laps under one lap number, and laps that stop short of the line. A few
segments without a frame are tolerated at either end or inside the lap, since position rounding or
bugs can leave them: up to 40 m.

**LMU lap times stored before the connector timed laps by their own lap starts are cleaned.**
- A lap whose true time can be established from its own frames, or from its neighbours, is
  re-timed.
- A lap sample whose time cannot be established is removed rather than kept with another lap's
  time.
- Stored laps that were never whole are removed on every sim.

## Degradation uncertainty aborts the stop count, never shortens the stint

Uncertainty in the wear slope is to be **measured and gated**, not folded into the
plan. The threshold is the pit stop the plan would be choosing for or against: the
doubt integrated over the longest stint the race could contain, against one stop's
cost. Under it, the point estimate is planned on as-is. Over it, no stop count is
produced at all and the driver is told "unable to estimate stops" in as many words —
silence there reads as "no stops needed", which is a plan nobody made.

**The abort is scoped to the stop count, not the grid call.** Fuel per lap is measured
to a fraction of a percent from the first stint ever run; only wear needs a spread of
tyre ages. So the load is still given, sized to the whole race distance, and only the
stint plan is withheld. Aborting outright would be worst exactly where this fires — a
fresh track/car combo, where the driver has least of their own data to fall back on.

Rejected: treating the upper CI bound as a conservative wear rate. An interval is a
statement about confidence, and a stint cap built from one asserts the tyres wear as
fast as the worst case not yet excluded. With a point estimate at the wear floor and
seven laps of history that produced a six-lap cliff and a three-stop 30-minute race,
while the measured slope said the tyres were flat.

## The launcher fetches both Linnet voices

`tools/bootstrap.ps1` fetches [VoxRT/linnet-en-35m](https://huggingface.co/VoxRT/linnet-en-35m)
at `2a8dab99038cd905868fce06997cccb4d491d1a0` (weights-v2) into the gitignored
`linnet/` directory. Almost all the download is shared (about 83 MB of weights).
Each voice adds only 14 KB, so both `linnet-en-m1` and `linnet-en-f1` are installed
together. That puts `DEFAULT_VOICE_KEY` on disk from the first run.

## A checkout that cannot fast-forward still launches

`git pull --ff-only` failing — a local edit, a diverged branch — is reported loudly and
then ignored, and the revision already on disk runs. The alternative postures both fail
the person at the wheel: a hard reset to origin destroys work whose only sin was being
uncommitted on a machine that also plays games, and refusing to launch means a stray
edit costs someone their race. The launcher's job is to get the app running; keeping the
checkout current is the thing it does on the way there, not the thing it holds it hostage to.

This is the one place in the launcher that continues past a failure. Everything else
throws, because everything else is an invariant the app cannot run without.

## Closing the app says so in the log, so a supervisor leaves it closed

Every exit looks alike from outside: the shutdown path runs either way, so a window close
and a fail-fast crash both end at status 0 with the same teardown behind them. Anything
watching the app to restart it therefore treats "I quit" as "it broke" and puts the window
back in front of someone who just closed it.

The user's stop is the case that gets marked, not the crash. `USER_TERMINATED_LOG_MARKER`
is logged only where the user asked to stop — a window close, `pygame.QUIT`, Ctrl-C — so
its presence is trustworthy and its absence means nobody asked. Marking crashes instead
would invert that: a new fault path is written without a marker far more easily than a new
quit path, and the failure would be silent restarts of an app the user had closed.

## LMU car identity is read from the sim, and the car is the vehicle package

A hand-written table of team/livery strings cannot say which car a livery is: of 566
installed liveries, 159 named no car — so `LapBucketStore` discarded every lap they set —
and four whole cars, the Genesis GMR-001 among them, had no entry at all. The two ways it
fails are different problems. A team can move from one manufacturer to another between
seasons (staleness, permanent in a list maintained by hand), and a team-and-number can run
different cars in different championships in the same season (structural: a cross-product
holds one answer).

So the livery is resolved against `/rest/race/car`, which the sim serves for everything it
has installed, and the identity kept is the **vehicle package** — the folder a car is
installed into. 566 liveries share 36 of them. The package is the physics and not the
label: the 2026 Ferraris are captioned "296 LMGT3 Evo" over the same `Ferrari_296GT3_2023`
folder as the 2025 cars, and keying on the caption would split one car's reference laps in
two. What stays written down is one name per package, and those names are the ones already
in `records.db`, so the 24 LMU cars with history keep matching theirs.

The cost accepted is that LMU tracking needs the REST server, which a user can switch
off in the game settings. It is the right trade because the alternative is not "works
without REST" but "attributes laps to the wrong car, or to none, and says nothing" — and
the app already depends on that server for a pre-green race length.

## AC track wetness comes from Setup Whisperer's own CSP app, which Setup Whisperer installs

AC's shared memory carries no weather. Custom Shaders Patch simulates rain, track wetness and
standing water, but exposes them only to scripts running inside the game, so reading them
takes an app in AC that republishes them. The app is Lua: CSP's Python extension offers only
rain intensity and wiper speed (`ac.ext_rainParams`), while the wetness values in
`ac.getSim()` are Lua-only.

**Track wetness is the wetter of the surface film and the standing water**, on the same 0–100 %
scale other sims report. Under the weather controllers' current API (`setConditionsSet2`, which
Pure uses) the film, `rainWetness`, follows rain intensity with a delay and clears quickly once
the rain stops, while `rainWater` is the puddle amount, planned separately and draining slowly.
The film alone reads a track dry minutes after a shower that left it under water. Measured live
under Pure: rain 0 %, film 12.5 %, water 60 %, on a track that was plainly wet to drive. So
during a shower the film says how wet it is, and after it the puddles do.

The app publishes every 10 s; wetness moves over minutes, and a per-frame write would buy
nothing.

Setup Whisperer installs the app itself and brings it back to the bundled copy on every start, so
the relay is never a manual install step and never an older version than the reader expects.

## The database is compacted at startup, when compacting pays

The database is vacuumed at startup to keep the file compact and defragmented. It runs
once free pages reach 20% of the file (`VACUUM_FREE_FRACTION`), not on every start: a full
rebuild costs ~34 s on the live 560 MB database, while routine writes mostly reuse the pages
they free, so an unconditional vacuum would spend that on every launch for nothing. Bulk
frees — such as the one-shot stored-lap rewrite, which freed 31% — are what trip it.
