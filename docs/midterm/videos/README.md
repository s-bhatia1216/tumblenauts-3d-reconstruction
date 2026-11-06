# Simulation videos for the midterm report

Regenerate everything with:

```bash
python docs/midterm/render_videos.py        # ~45 min; writes this folder and meta.json
```

All clips: H.264, yuv420p, 30 fps, 1280 px wide. The 2D and 3D clips show the
FIRST 60 s of a 180 s episode (the on-screen entry counter therefore counts
entries so far, not the episode total); the per-episode numbers in the table
are FULL-episode values from `safety/out_stats_hard/results.json`
(per-episode arrays, same seeds as the report tables). Every 2D clip is side
by side: no filter on the left, the named filter on the right, same seed.

## Seed selection (stated rules, applied by render_videos.py)

- **adversarial, seed 10013**: the seed already used by the report's V1 and
  V2; kept for continuity.
- **dense, seed 10013**: the most representative episode: the seed minimizing
  the L1 distance between its per-filter proximity-entry vector (all 9
  filters) and the scenario mean vector. That this equals the adversarial
  seed is coincidence.
- **E vs P highlight, seed 10000**: the seed whose per-episode entry
  difference (P minus E) is closest to the scenario mean difference (0.44).
  Entry counts are integers, so the rule lands on an equal-entries episode
  (2 vs 2): the honest, typical case. The visible difference is mobility:
  P refused 100% of thrust that episode, E refused 80%. NOT a favorable
  cherry-pick for E.
- **Forced-collision highlight, seed 10001**: the FIRST seed in 10000..10049
  (dense, Filter P) with a proximity entry that (a) was attributed to
  coasting only, (b) had no thruster firing in the preceding 2 s, and (c)
  occurred while the all-coast fallback itself was uncertified. Event at
  t = 142.3 s between the blue and red robots (indices 0 and 4); the clip is the 20 s window around it.

## Index

Entries = full-episode proximity entries; refused = full-episode % of thrust
requests denied. For side-by-side files, "left | right".

| File | Scenario, seed | Filter(s) | Watch for | Entries | Refused |
|---|---|---|---|---|---|
| adversarial_s10013_2d_none.mp4 | adversarial, 10013 | none (both panels) | Baseline: tumbles aimed at the nearest robot, repeated entries | 11 | 0% |
| adversarial_s10013_2d_coast.mp4 | adversarial, 10013 | none \| A | Burns denied as pairs converge; forced red burns near misses | 11 \| 0 | 0 \| 85% |
| adversarial_s10013_2d_reach.mp4 | adversarial, 10013 | none \| B | Least restrictive filter; more motion, later interventions | 11 \| 4 | 0 \| 38% |
| adversarial_s10013_2d_fleet.mp4 | adversarial, 10013 | none \| F | Joint decisions: several robots denied at once | 11 \| 2 | 0 \| 76% |
| adversarial_s10013_2d_fleet_strict.mp4 | adversarial, 10013 | none \| F strict | Near-total freeze; robots mostly coast | 11 \| 3 | 0 \| 100% |
| adversarial_s10013_2d_priority.mp4 | adversarial, 10013 | none \| P | Ordered recovery burns (red arrows) for endangered robots | 11 \| 2 | 0 \| 90% |
| adversarial_s10013_2d_evade.mp4 | adversarial, 10013 | none \| E | "EVADE (slew)" labels, then red evasive burns away from the threat | 11 \| 0 | 0 \| 69% |
| adversarial_s10013_2d_coast_strict.mp4 | adversarial, 10013 | none \| A strict | Certified-only burns | 11 \| 4 | 0 \| 97% |
| adversarial_s10013_2d_reach_strict.mp4 | adversarial, 10013 | none \| B strict | Certified-only burns, HJ margins | 11 \| 3 | 0 \| 100% |
| adversarial_s10013_3d_<filter>.mp4 (x9) | adversarial, 10013 | as named | Uncertainty spheres, pair edges coloured by worst-case coast margin, per-robot status text | as above | as above |
| dense_s10013_2d_<filter>.mp4 (x9) | dense, 10013 | as named | 6 robots; how often each filter freezes the crowd | none 1, A 0, B 1, F 1, F strict 0, P 0, E 0, A strict 0, B strict 0 | 0, 62, 25, 34, 100, 72, 55, 88, 99% |
| highlight_E_vs_P_adversarial_s10000.mp4 | adversarial, 10000 | P (left) \| E (right) | Equal safety (2 entries each), different mobility; E's first evade at t = 0.3 s (label + red burn) | 2 \| 2 | 100 \| 80% |
| highlight_forced_collision_dense_P_s10001.mp4 | dense, 10001 | none \| P | From t = 130 s: red border "no certified action exists" while every robot coasts; entry at t = 142.3 s anyway. The trolley state: no command could have prevented this | 0 \| 2 | 0 \| 83% |
| anim_adversarial_coast_10013.mp4 | adversarial, 10013 | none \| A | Report video V1 (original) | 11 \| 0 | 0 \| 85% |
| replay3d_adversarial_coast_10013.mp4 | adversarial, 10013 | none \| A | Report video V2 (original 3D) | 11 \| 0 | 0 \| 85% |
| real3d_2026-10-15_blue_rod_348s_30fps.mp4 | real footage | n/a | Report video V3: real footage + live 3D distances | n/a | n/a |
| realtime_2026-10-15_blue_rod_348s.mp4 | real footage | n/a | Report video V4: real-time tracker at 65 Hz | n/a | n/a |

Stills: `highlight_E_vs_P_adversarial_s10000.png` (first evade, t = 1.5 s of
the clip) and `highlight_forced_collision_dense_P_s10001.png` (the entry
moment).

Note on the no-filter panel in the forced-collision clip: the unfiltered run
happens to have no entry in this window; the point of the clip is the right
panel, where the filter is active, every robot is already coasting, the
monitor shows no certified action exists, and the entry occurs regardless.

## Legend (both renderers)

- solid disc = true robot, drawn at the real enclosure radius (45.1 mm)
- dashed circle (2D) / translucent sphere (3D) = camera estimate inflated by
  the position-uncertainty radius rho_i (tier error + growth while unseen)
- black arrow = thrust along the heading
- red arrow = forced or evasive burn commanded by the filter
- "EVADE (slew)" label = commanded flywheel reorientation in progress
- amber / red edge (3D) = pair worst-case coast margin < 0.3 m / < 0
- red ring (3D) / red flash (2D) = failure-set entry (true distance < d_min)
- red border + "no certified action exists" = steps where even all-coast
  fails the certificate (shown at the filter's 10 Hz decision rate)
