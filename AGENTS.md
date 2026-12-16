# OpenV

Agentic shopper-behavior intelligence that plugs into a store's existing security cameras.
Cameras are the sensor. The agent layer is the product.

## Hard constraints (non-negotiable, check before adding any dependency or feature)

### 1. No AGPL dependencies. Ever.

OpenV ships under the MIT license. An AGPL-3.0 dependency would force every downstream
user who runs OpenV as a network service to publish their own source, which defeats the
point of a permissive release. Keep every dependency permissive.

**Banned:** `ultralytics` (any YOLO v5/v8/v11/v26 from Ultralytics), and anything
transitively pulling it in.

**Approved:** RF-DETR and D-FINE (Apache 2.0), supervision (MIT), ByteTrack and BoT-SORT
(MIT), MMPose / RTMPose (Apache 2.0), MediaPipe (Apache 2.0), Frigate (MIT),
OpenCV (Apache 2.0).

Before adding a dependency, check its license. If it is AGPL or GPL, find another one.

### 2. Privacy posture is structural, not a setting

This is what keeps us out of BIPA and EU AI Act exposure. Damages run $1,000 to $5,000 per
violation, and the 2024 amendment (PA 103-0769) made repeat collection from the same person
a single violation rather than one per scan, which is the difference between an existential
number and a large one.

Be precise about the caselaw, because the precision is the sales argument. *Arnold v.
Target* (N.D. Ill., MTD denied Nov 2024) and *Jankowski v. Home Depot* (filed Aug 2025) are
**facial recognition for loss prevention**, not behaviour analytics. That is the category we
deliberately avoid, not the one we are in. What they establish is procedural and still
matters: plaintiffs pleaded **on information and belief from news articles** and survived
dismissal, and *Figueroa v. Kronos* makes software vendors directly liable with no privity.
**A clean posture wins the case. It does not prevent the case.**

The posture is genuinely strong on the merits: BIPA's definition is a closed list (retina,
iris, fingerprint, voiceprint, scan of hand or face geometry) that excludes photographs and
physical descriptions, and *Zellmer v. Meta* (9th Cir. 2024) holds that data which cannot
identify an individual is not covered at all. Two honest limits on how we describe it:

- "No retention" is a **data-minimisation** argument, not a scope argument. BIPA's verbs are
  "collect, capture"; GDPR processing includes collection. GDPR applies to the pipeline even
  though the output is anonymous.
- MediaPipe computes all 33 landmarks including the facial ones. `pose.py` reads out only
  indices 11-16. The claim we can defend is **"no facial landmark value is ever read out,
  persisted, or transmitted"**, which is checkable in five lines. Not "we never compute
  anything facial."

- **Never** compute, store, or transmit face embeddings or any biometric identifier.
- **Never** persist raw video or raw frames beyond the processing buffer.
- Track IDs are session-scoped. They die when the person leaves frame. No re-identification
  across sessions, across days, or across stores.
- Only anonymized event JSON leaves the edge.
- No emotion or micro-expression inference. It is scientifically contested and legally
  radioactive under EU AI Act Recital 44 and Art. 5.

If a feature request needs any of the above, it is a product decision for Nikolai, not an
implementation detail to quietly add.

### 3. Build the solved 80%, not the demo-flashy 20%

Traffic, path, dwell, zone interactions and the pass-by to pickup funnel are buildable now
and are where the value is. SKU-level identification and gaze are not reliable from a
ceiling camera and are deliberately out of scope until Phase 3 hardware.

Products are known through the retailer's store map (`storemap.py`), never through
vision. That is not a workaround for the hardware limit, it is the better source: the
retailer's planogram is the authority on what is on a shelf, and a camera would only be
guessing at what they already know.

## Architecture seam

`pipeline.py` yields a normalized `FrameResult` stream. Everything downstream (zones,
events, agent) consumes that stream and nothing else. Keep that seam clean, it is what
lets the detector swap out without touching the product layer.

Person ground position is `Box.foot_point` (bottom-center), not box center. Zone
membership is always computed on the floor plane.

`floor.py` turns image pixels into store floor coordinates through a single
homography, because the floor is a plane and stores already have floor plans.
That decision to anchor everything on the floor plane is what makes it work with
no rework, and it is the layer a multi-camera bird's-eye view sits on: several
cameras sharing one coordinate space. Only foot points project, points above the
horizon return `None` rather than a plausible lie, and **four correspondences
report no reprojection error at all** because eight equations for eight unknowns
fit exactly whatever the points are. The fifth point is the only automatic check
that the calibration is on the ground plane; `floorview.rectify` is the manual
one.

That horizon guard reads the sign of `w`, and a homography is only determined up
to scale, sign included. `cv2.findHomography` does not promise one, so `_solve`
normalises it against the calibration points, which are on the ground plane by
construction. Without that the guard inverts and **refuses every real floor point
while accepting everything past the horizon**, which shows up as an empty
`positions` table and no error anywhere. It fires on shallow-pitch
corner-mounted cameras, which is the common retail geometry, and not on the
near-overhead clip in `data/`. Do not remove the normalisation.

Stitching a shopper across cameras is a form of re-identification, so it collides
with constraint 2. Spatial-temporal handoff on the floor plane (a track leaving
one frustum where another enters) needs no appearance model and keeps the posture
intact. Appearance-based re-ID does not. That is a product decision, not an
implementation detail.

`fusion.py` is the spatial-temporal version, built. Its input is `Observation`:
camera, track id, time, x, y. A test holds it to those five fields and to
importing nothing that touches pixels. **Do not add a sixth field.** Anything
describing how a shopper looks would have to enter there, and that is the
appearance model the paragraph above rules out.

Four rules in it are load-bearing, and each was found by scoring against
ground truth on the synthetic three-camera store (`demo.simulate_cameras`,
which knows which shopper each camera track really was):

- **When two shoppers could both be the match, neither is.** A new track
  starts and `ambiguous` is counted. Splitting inflates the count. Guessing
  swaps two shoppers' paths half the time.
- **A new camera track is held one sample before it is placed**, then compared
  with where each fused track actually was. Deciding on arrival means
  predicting a second ahead, and at an aisle end that is over a metre wrong.
- **A pickup across a gap must agree on direction of travel.** Without it, a
  shopper walking in through the door is merged with the one who just walked
  out. That one rule took blended tracks from about 8% to none.
- **Position smoothing stays light (0.85).** At 0.6 the straight-line lag at
  corners alone was splitting one shopper in five.

**A fused count that matches the truth proves nothing.** Before the direction
rule the count was within 5% of the real number and 8% of tracks held two
people: splits and wrong merges cancelling. Score fusion on blended tracks and
whole tracks, never on the count. `tests/test_fusion.py` does.

The numbers to quote, synthetic only: ten runs, 1,100 shoppers, no blended
track, 85% whole, count 16% high. Clean calibrations and exact clocks. It has
not run on two real cameras, and calibration disagreement and clock drift are
what will decide `merge_radius` there.

`fuse_sessions` refuses sessions that do not overlap in time. That refusal is
the difference between fusion and cross-day re-identification, so it is not a
convenience check. `--same-start` exists for footage processed after the fact
and is the operator's statement, not a bypass.

A fused session reads as the whole store. `analyze` gathers each zone's funnel
from the camera that measured it and re-ranks against a store-wide median.
`fusion_links` records which camera track became which fused track, which is
what lets a brand under two cameras count a shopper once.

`mapview.py` and the 3D map show positions, so they are **operator views, not
exports**. They are deliberately absent from the outbound-module list in
`tests/test_privacy_posture.py`. Markers are renumbered per scene and no stored
track id reaches the page. Nothing for a third party is built from them.

## Milestones

- **M0** video in, people detected, stable track IDs out  (done)
- **M1** zone polygons, visit records with dwell, per-zone funnel  (done, SQLite)
- **M2** pose and reach detection  (done, true-positive validated on real footage)
- **M3** analysis + agent, diagnosis and recommendation  (done, agent path unrun)
- **M4** live camera end to end  (done for the software path; unrun on a real
  fixed camera, which is the outstanding gate)
- **M5** floor coordinates, camera fusion, 3D store map  (built; fusion verified
  on synthetic cameras only, unrun on two real ones)
- **M6** agent tools and chat  (built, tested against a scripted client, unrun live)
- **M7** re-measurement, digest, webhook  (done)
- **M8** store map, product and brand numbers, export  (done on synthetic data;
  unrun against a retailer's real planogram, which is its gate)
- **M9** multi-store  (rollup across export files done; shared database not started)

`docs/roadmap.md` is the fuller account of each.

`openv live` writes to the same event store the offline pipeline does, so a live
session is analysable afterwards with the same `openv analyze`. It also accepts a
video file as its source, which is what makes the live path testable and demoable
with no camera present. **Looping a file into the event store double-counts
shoppers on every pass**: fine for a demo, meaningless as a measurement, and the
CLI warns rather than producing confident nonsense.

**The agent never computes and never executes.** `analysis.py` computes every number
deterministically and `agent.py` only writes prose over the result. A model doing
arithmetic on raw rows would be unauditable, and a retailer argues with the numbers
before the advice. Recommendations are stored with status `proposed`; no code path
sets `approved`, because approval is the liability gate.

**OpenV measures zones, not products.** The cameras cannot see what is on a shelf.
A product, brand or category exists only where the store map supplies it, and the
agent's system prompts forbid inventing a SKU, brand, or price in every case. With no
map it cannot say "move SKU-204", and says so.

**A number belongs to a brand only where the brand has the zone to itself.** A reach
lands in a zone. One brand in the zone: the zone's funnel is the brand's funnel. Several:
each reach was for one of them and the data does not say which. `products.py` reports
that zone as shared and gives the brand no number there.

**Never split a shared zone's reaches by facings, or by anything else.** It produces a
tidy number per brand, every one of which is an assumption about shoppers presented as
a measurement of them, and it is the exact assumption a brand is paying to have tested.
Share of facings is exported as a fact about the shelf and labelled as not being a
share of reaches. The same rule holds for a single item, and for the pooled rate in
`rollup.py`, where a store with no number contributes nothing.

Zone granularity is therefore the granularity of product insight. The answer to "we
cannot measure this brand" is a zone drawn over its section, not a cleverer formula.

**The store map is recorded with the session**, like the zones. Planograms are reset
every few weeks, so what was on a shelf is a fact about a session, and reading last
month's reaches against this month's map would hand them to whatever replaced the
product. Product analysis is per session for the same reason, and a brand's shoppers
are counted once across its fixtures, which only means anything inside one session.

**A fixture that was not watched is not a dead fixture.** A mapped shelf in a session
with pose off, or with no zone drawn, reports as not measured. Calling its products
untouched would be an accusation with no observation behind it.

**`export.py` is the only thing built to leave the store for a third party**, so it is
where "anonymised" has to be a property of the bytes. It is built from `ProductAnalysis`,
which holds aggregates only. There is no code path from a track id, a position or a
frame to it, and `tests/test_export.py` walks every key of the output. Keep it that
way: a per-shopper row, a timestamped event, or a path in that file is a product
decision for Nikolai under constraint 2, not a field to add.

`--brand` narrows an export to one brand and counts the others without naming them.
That is commercial confidentiality between a retailer and its suppliers, and is
separate from shopper privacy, which is the same in both files.

`openv demo-store` writes **synthetic** sessions, labelled as such in the store. They
exist so the product layer can be run with no camera. They are evidence of nothing, and
the README table quoted from them is pinned by a test so it cannot drift.

The deterministic layer must keep working with no API key. It is the floor of the
product, and `openv analyze` is the command that proves it.

Zone `kind` decides which body point membership is tested against, and that is the
whole difference between a visit and a reach. `shelf` zones test **wrists**, every
other kind tests **foot points**. Both go through one `_PresenceMachine`, so the
debounce and backdating logic is written and tested once.

**A flat shelf zone cannot tell a hand at the shelf from a hand between the camera
and the shelf.** A shopper pushing a trolley registers inside the polygon with both
hands. Arm extension (wrist-to-shoulder distance in units of shoulder width) is what
separates them, and it is why `min_arm_extension` exists.

Arm extension divides by **apparent** shoulder width, which collapses when a shopper
turns side-on, so the raw ratio runs away and passes a hand on a trolley handle. The
same grip measured 1.3 facing the camera and 4.1 in profile. Three things fix it and
all three are load-bearing: floor the denominator at 0.20 of standing height, skip
bodies clipped by the frame edge, and set the threshold to 2.5.

Verified on `grocery-store.mp4`: 7 reaches before, 1 after, and the survivor is a
genuine reach into a shelf. That closes true-positive validation. It rests on one
reach episode by one shopper, so 2.5 is provisional on the sensitivity side.

**The threshold is probably calibrated on an artifact, and the likely error is
missed reaches.** The one validated reach is anatomically implausible: the arm
measures 0.52 to 0.57 of box height where a real arm is about 0.44, and apparent
shoulder width is 0.08 to 0.16 where anatomy says about 0.23. The mechanism is
almost certainly that the shopper's lower body is occluded by their trolley, so
the box stops short of the floor, standing height is underestimated, the floored
denominator is too small and the ratio inflates.

That is the normal retail case, not an edge case: trolleys, baskets and low
shelving occlude shoppers below the waist constantly. A shopper whose whole body
is visible while genuinely reaching should measure about 1.9 by anatomy
(arm 0.44 of height over shoulders 0.23), and would be **missed** at 2.5.

Corroborating: 886 wrist measurements across two basketball players, who extend
their arms constantly and are fully visible, top out at 2.16. Nothing reaches
2.5.

So the earlier claim that 2.5 "sits in a gap" holds for those two clips and does
not generalise. Resolving this needs footage of a reach with the whole body
visible. Do not retune on the evidence currently in the repo, and do not treat
the current sensitivity as established.

**Two occlusion-proof denominators were tried and both fail.** Recorded so nobody
spends the afternoon rediscovering it:

| denominator | reach | non-reach | separates |
|---|---|---|---|
| `0.20 * box height` (current) | 2.59-2.84 | 1.16-2.49 | yes, margin 0.09 |
| `1.24 * upper arm` | 1.36-1.58 | 1.16-1.75 | no |
| wrist-shoulder in upper arms | 1.69-1.96 | 1.69-2.17 | no |

Upper arm is the obvious fix, being a rigid segment that occlusion cannot touch,
and it produces anatomically believable numbers and no discrimination at all.
The third row explains why the whole elbow-geometry family fails: **the trolley
grip is straighter than the reach**, 2.17 against 1.96, because arms hang
straight pushing a trolley and bend reaching into a shelf.

So the current heuristic separates on the available data, and probably for a
reason that will not hold. The alternatives that would hold do not separate.
Both point the same way: arm extension alone is marginal, and the real fix is
depth or geometry rather than a cleverer ratio, which is what "a flat shelf zone
cannot tell a hand at the shelf from a hand in front of it" was always saying.

Specificity is better evidenced. On `people-walking.mp4`, an overhead concourse
where nobody reaches for anything, 29 shoppers crossed a shelf zone and produced
0 reaches at 2.5, against 4 at the old 1.6 and 43 with the gate off. Pooling both
clips, every non-reach measures at most 2.49 and the genuine reach at least 2.59,
so the default sits in a gap rather than flush against the data.

**Never tune this by eye again.** Two fixtures of real keypoints, and
`tests/test_reach_fixture.py` runs the detector against both:
`reach_poses.json` is sensitivity plus specificity on one grocery shopper,
`walking_poses.json` is specificity across 15 bodies, trimmed to the hardest
negatives. Every other reach test builds poses by hand with shoulders square to
the camera, which is precisely the assumption that hid this bug.

Zone JSON is deliberately not gitignored even though `data/` is, because the
polygons are half of how a fixture was produced.

The event store is SQLite for now. The schema is deliberately plain so it ports to
Postgres unchanged when cross-store aggregation lands. A visit is the durable record,
not separate enter/exit rows: enter, exit and dwell are all derivable from it.

**The store records what a session was measured against, not only what it
measured.** Each session persists its zone set (name, kind, polygon) and whether
pose ran. Three defects shared the absence of that: a shelf with no reaches left
no row, so the deadest fixture was the one `analyze` could not mention; `measure`
matched sessions on a zone's name alone and produced a confident p-value across a
moved polygon; and a `.db` was unreadable without the zones file beside it. Now a
drawn shelf watched with pose on and never reached is a `dead` finding, `measure`
returns `not_comparable` when the polygon changed, and the live console opens a
fresh session when its zones change so one session id never mixes two boundaries.
A session that predates this reports its zones as unrecorded, not as empty.

## Theme

One set of tokens, `src/openv/web/static/theme.css`, for the live console, the
3D map and the plan drawing: near black, hairline rules, uppercase micro-labels,
monospace for measurements, one accent for what is live, and red, amber and
green for severity only. `planview.py` repeats the values, since an SVG that is
handed on has no stylesheet.

No font files and no CDN. The console has to load on an edge box with no
network, and `static/brand.css` and `static/fonts/` are gitignored as the
private brand layer: the server loads them after the theme when they exist. New
pages take colours from the tokens and add none of their own.

`docs/wordmark.html` is the source of the animated wordmark in the README. Its
`draw(t)` is deterministic, so the GIF is that page stepped frame by frame.
`docs/map3d.gif` is the demo replay captured the same way from `openv map3d`
output. Regenerate both when the theme or the map changes, so the page a
visitor sees first is the product as it is.

The 3D map is a plain canvas with its own projection, not a 3D library. Keep it
that way unless the scene outgrows a few hundred polygons.

## House style

No em dashes in any prose or docs. Use commas, colons, periods.
