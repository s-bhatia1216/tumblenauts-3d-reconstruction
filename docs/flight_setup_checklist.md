# Tumblenaut ZeroG Flight: Camera and Setup Checklist

For: Sneha. Print this and check boxes as you go. Each item has a one-line
reason so you can adapt if something changes on the aircraft. Items marked
[TBD] are finalized after the ChArUco calibration footage is reviewed.

The goal of every camera item: after the flight I reconstruct each robot's 3D
track from the tags, measure robot-robot distances, and refit the motion
model. That needs synchronized footage, a known lens mode, tags big enough to
read, and at least two cameras seeing each robot at any moment.

---

## 1. Before flight week (lab)

**Robots**

- [ ] Finish the inspection sheet for every flying robot (LED, charging, IMU,
      SD, comms, loctite). Only Z2 is fully checked off today.
- [ ] Measure thrust for Z6 to Z10 on the scale (the sim uses per-robot
      thrust; Z1 to Z5 are done).
- [ ] Verify each robot's tags against the registry (robots_zerog.json):
      three tag16h5 side tags and one tag25h9 bottom tag per robot, correct
      IDs, printed at the standard sizes (side 38.4 mm across, bottom
      59.2 mm). A wrong or swapped ID silently corrupts the tracks.
- [ ] Tags flat, clean, matte, firmly glued at the corners. A peeling corner
      breaks corner detection, which is what the 3D position comes from.
- [ ] Resolve Alpine (Z2) low thrust or swap it out of the active three.
- [ ] Pick and mark the drifter (Mermaid Z10 was the candidate) so it is
      obvious on camera which robot is unactuated.

**Cameras (6x DJI Osmo Action 6)**

- [ ] Set ALL six cameras to the identical mode: 4K, 60 fps, widest FOV,
      **stabilization OFF**, audio ON. My lens model (f = 1270 px) is
      verified in this exact mode; stabilization warps the lens model and
      ruins the reconstruction. If you need 120 fps for a specific reason,
      tell me first: the lens model is unverified there.
- [ ] Date/time set on all cameras (helps match files to cameras later).
- [ ] SD cards: 256 GB or more per camera, formatted. 4K60 is roughly
      30 GB/hour; plan for the full flight plus taxi time.
- [ ] Batteries: one in each camera plus at least one spare per camera,
      fully charged. Label spares by camera.
- [ ] Label each camera body AND its mount position (1 to 6) with tape. The
      reconstruction needs to know which file came from which position.

**Calibration anchors (scheme validated on the 2026-11-10 lab runs)**

- [ ] Two 155 mm tag36h11 AprilTags (ids 0 and 1, the existing A4 prints) flat
      on the mattress, about 0.75 m apart, fully visible to the overhead
      cameras. These ARE the world frame: origin at tag 0, x toward tag 1,
      z up, scale from the 155 mm print. Verified: both rod cameras recover
      their pose from them with 1 to 2 cm run-to-run repeatability and the
      two cameras agree on the tag spacing to 1.3 cm over 0.75 m.
- [ ] Do not move the two tags between runs. If one moves, say so near a
      camera and re-measure nothing; the frame just restarts from that run.
- [ ] Floor-level cameras CANNOT see mattress tags (grazing angle; verified:
      zero detections from all three floor cameras). Give them their own
      anchors: two more 155 mm tag36h11 prints (ids 2 and 3), upright
      against a wall or on wedges, facing the floor cameras, somewhere the
      overhead cameras can also see them.
- [ ] Wall ChArUco boards: the 7x5 / 33 mm / 25 mm DICT_5X5_100 prints are
      too fine from across the net (25 mm markers are ~14 px at 2 m; only
      the nearest rod camera decodes a handful). If wall boards are wanted,
      reprint at 2 to 3x size (70 to 100 mm squares) and give the second
      print a different marker id range. Otherwise skip them; the AprilTag
      anchors are sufficient and far more robust.

**Dry run (strongly recommended)**

- [ ] Assemble the full rig once in the lab: frame, net, mattress, boards,
      all six cameras mounted. Record 2 minutes with a robot held and moved
      through the volume, and send me the six files. I will confirm tag
      detection rates, board visibility and sync before you fly.

---

## 2. Launch day: rig setup (before boarding or during integration)

**Frame and cameras**

- [ ] Mount all six cameras at their numbered positions; clamp plus zip-tie
      backup (per the ESDP).
- [ ] Aim for four distinct viewing angles with overlap: at any point inside
      the net, at least two cameras should see it. Two robots seen by two
      cameras at once is what lets me measure the tracking error.
- [ ] The two stereo pairs: mount each pair on the same rail, pointing the
      same way. **Measure each pair's camera-to-camera distance with the
      tape to the millimetre and write it here:**
      pair A: ________ mm, pair B: ________ mm.
      This baseline is what puts everything into one shared frame.
- [ ] Measure and record each camera's position from the net corner you
      declare as origin (x, y, height), and photograph the whole rig from
      two angles. Rough is fine (tape measure); the boards refine the angles.
- [ ] ChArUco boards fixed to the mattress at the planned spots, flat, not
      overlapping any seam or strap [TBD layout]. Check each rod camera's
      live view: the board must be fully in frame and not washed out.
- [ ] Check lighting on the live view: tags and boards readable, no hard
      glare on the boards. Avoid pointing any camera straight into a cabin
      light.

**Recording and sync procedure (the most important part)**

- [ ] Start all six cameras BEFORE the first parabola and leave them
      running. I sync cameras by their audio, and a continuous file syncs
      best.
- [ ] Immediately after all six are rolling: stand centrally and do THREE
      sharp claps about a second apart, close enough that every camera
      hears them. Then hold a robot with its LED blinking where all cameras
      can see it for five seconds (visual sync backup in cabin noise).
- [ ] **If any camera is stopped for any reason (battery, SD, bump): after
      restarting it, repeat the three claps + LED hold.** Every new file
      needs its own sync event.
- [ ] Battery plan: swap between parabola sets, one camera at a time, and
      re-do the sync event after each swap round.

**Robots and base station**

- [ ] Robot SD logging and IMU logging started; note the time.
- [ ] Before closing the net: hold each active robot up to a camera so its
      side tags are clearly visible for a few seconds, and say its name out
      loud (the audio track becomes the label).
- [ ] Base node + laptop connected and receiving telemetry from all three
      active robots.

---

## 3. During flight: per-parabola log

Keep this sheet on a clipboard. One row per parabola; details can be short.

- [ ] Each parabola: note the parabola number out loud near a camera
      ("parabola seven") — it timestamps the microgravity windows in the
      audio for free.
- [ ] Log per parabola: which robots are in the net (IDs), which is the
      drifter, anything unusual (robot stuck in the net, tag ripped, robot
      swapped, camera bumped, battery swapped).
- [ ] If a camera is knocked or re-aimed: note the parabola number, and
      re-do the sync event at the next break. The boards let me recover the
      new angle, but only if I know when it changed.
- [ ] If a robot is swapped: show the incoming robot's tags to a camera and
      say its name, same as setup.
- [ ] Lunar (0.16 g) parabolas, if flown: just note which parabola numbers
      they are.

| Parabola | Robots in net | Drifter | Notes |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| ... | | | |

---

## 4. After the flight

- [ ] Stop cameras only after a final three-clap sync event.
- [ ] Photograph the rig again from the same two angles as setup (shows any
      drift in camera positions).
- [ ] Collect all six SD cards; do not delete or rename anything on them.
- [ ] Write down the camera-position-to-SD-card mapping while it is fresh.
- [ ] Pull the robot SD logs (IMU + video) the same day and back everything
      up twice before anyone reuses a card.
- [ ] Send me: the six camera files, robot logs, the filled parabola log,
      the two baseline measurements, the camera positions, and the rig
      photos.

---

## Quick reference: what breaks the reconstruction

| If this happens | Consequence | Fix in the moment |
|---|---|---|
| Stabilization left ON | Lens model invalid, positions wrong everywhere | Set it off, note the parabola it changed |
| No sync event after a camera restart | That camera's file cannot be aligned | Three claps + LED hold, any time |
| Only one camera sees a region | No error check there, weaker tracks | Re-aim at the next break, note it |
| Board blocked or moved | That camera's angle calibration is lost | Re-seat the board, note the parabola |
| Tag peeling or dirty | Robot invisible to the pipeline | Re-stick or swap the robot |
| Unknown stereo baseline | No shared frame, no keep-out checks | Measure it, even after the fact |
