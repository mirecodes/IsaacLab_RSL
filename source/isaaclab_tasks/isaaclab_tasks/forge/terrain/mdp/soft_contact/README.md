# RFT soil: static branch and slope weakening

## Why

The RFT force `xi * alpha(n, v / |v|) * depth * area` depends on the *direction* of the velocity,
not its size, so it has no static branch. With the force held over the step `dt`, a loaded foot
sinks, gets the full force, is thrown back, gets nothing, and repeats: a 200 Hz relay that creeps.
A fall cone crept out of the soil from 44 to 35 mm; a resting mk2 foot on 20 deg slid downhill
at 108 mm/s. Filtering or velocity regularization cannot fix this, since any force that is zero
at `v = 0` balances a static load only while moving. The soil needs a memory of position.

## Static branch (`anchoring`)

Per buried element, every step:

```
depth_p = max(depth - v_up * tau, 0)                      # look-ahead depth
r       = max(r, depth)                                    # deepest-depth record
scale   = max(1 - (r - depth_p) / R_v, 0) if depth_p < r else 1
sigma_z = bearing_z(n) * scale                             # plate driven straight down
F       = sigma * min(depth_p, r) * xi * area

u = p_h - a, e = u / |u|                                   # lateral offset from the anchor a
sigma_h = drag_h(v)                    if |u| > R_h and moving outward   # plastic: original RFT
        = drag_h(e) * clamp(dot(u + v_h * tau, e) / R_h, 0, 1)  otherwise   # elastic spring
if |u| > R_h: a = p_h - e * R_h;  r = min(r, max(r - (|u| - R_h), depth + R_v))   # slip erodes r
```

| parameter | default | meaning |
|---|---|---|
| `static_bearing` | `True` | vertical stress from the bearing stress instead of the velocity direction |
| `unloading_rebound` `R_v` | 5 mm | rise off the record over which the bearing fades to zero |
| `lateral_anchor_init` `R_h` | 5 mm | lateral elastic range; per (env, body) in `SoftContactArticulation.lateral_anchor` |
| `lookahead_time` `tau` | 2.5 ms | damps both springs; the look-ahead depth never exceeds the record |

The record and anchor are per element, reset when the element leaves the soil or the env resets.
Erosion lets a lifted, dragged foot re-intrude from its current depth instead of its old crater;
an element within `R_v` of its record is carrying load and never erodes.

Both springs are explicit. With `C` the foot's capacity and `m` the mass it carries, they are
stable for `C * dt * (dt + 2 * tau) / (4 * m * R) < 1` (Jury). Use the largest foot load: at
Earth g on 20 deg (110 N on the 0.44 kg `TL_arm`, `dt` 2.5 ms) `R_v` 2 mm locks into the relay and
5 mm does not. Err large; a larger `R` only costs rest-offset accuracy.

Checked with a fall-cone penetrometer and a standing mk2 (harness in commit `9c5bd27` on
`olivefi/rft-repose`): the cone rests with zero creep and ripple, sliding forces match the
original RFT to < 1e-6, a resting foot on 20 deg holds with zero drift, and the fused and
reference paths agree to 1e-5. Sand identified at `xi` = 5.15e5 Pa/m at these defaults.

## Slope weakening (`slope_weakening`, `repose_angle`)

RFT is calibrated on a level bed, so on an incline a foot pushing downhill gets the full
level-bed shear. On a real slope the soil wedge in front of the foot is cut off by the free
surface (Marvi et al., Science 2014; Liao and Qian, arXiv:2603.06928). The fused kernel scales
the uphill part of each element's horizontal stress by the Coulomb passive earth-pressure ratio

```
K_p(phi, -theta) / K_p(phi, 0) = ((1 - sin phi) / (1 - sqrt(sin phi * sin(phi - theta) / cos theta)))^2
```

floored at `(1 - sin phi)^2` so a slope at the angle of repose stays walkable. Bearing, downhill
and cross-slope stress are unchanged. The ratio is 0.70 / 0.49 / 0.31 at 10 / 20 / 30 deg and
barely depends on `phi` below 30 deg, so set `repose_angle` (default 30 deg) to the soil's
measured angle of repose rather than tuning it. At `phi` = 38 deg (the 2026-10-27 trailer sand)
the slope up to which the velocity policies track 85 % of the command dropped from 20 to 15 deg
(ball foot) and 35 to 25 deg (X foot), closer to the hardware.

## Switches

On the RFT tasks, which mix the three RFT models:

```
env.scene.robot.contact_model.anchoring=false        # original RFT: no bearing fade, anchor, look-ahead
env.scene.robot.contact_model.slope_weakening=false  # RFT blind to the slope
```

## Known limits

* No resistance to extraction, and a purely vertical lift falls back to its old record.
* Lateral step loads above ~0.6 `C` slip once before holding; ramped loads hold up to `C`.
* A `MixedModel` launch uses the max `tau` and `R_v` over its sub-models.
* Substeps must be 1: the outer repo clears the external wrench after the first substep.
* Fixed-base articulations report zero body velocity, so RFT sees them motionless.
