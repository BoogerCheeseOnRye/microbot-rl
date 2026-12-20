# Design plan: one-module training tasks + tethered bench hardware

This is the 14-step planning record for the task extension and the first
real-world module design.  Every quantitative claim below was measured in this
workspace with the code in the repo, unless it is marked as an estimate.  The
hardware has **not** been printed or run yet.

## Constraints kept for every step

- Shape: 25 mm ball, two arms with tips 43.32 mm from the centre (86.6 mm tip
  to tip, 3.46 : 1), shoulder 17.9 mm across at 12.8 mm, octagonal taper to a
  7.3 mm nose.  The MuJoCo plant in `microbot_rl/single.py` is unchanged.
- Arm motion: yaw +/-1.4 rad and pitch -0.55 to +0.7 rad per arm, hinged at the
  ball centre.  Floor/deck contact only; no thrusters and no lift actuator.
- A 6 mm deck and 25-30 mm gap hops are allowed only when the ball underside
  clears the lower floor and lands on the far deck.  Arm tips may touch the
  lower floor inside a gap during the push; this is reported, not hidden.
- Mass target stays 12.3 g (11.3 g core + 2 x 0.5 g arms) so the same plant and
  friction numbers are used by simulation and the bench build target.

## Steps

1. **Check the live page first.**  Opened
   `https://boogercheeseonrye.github.io/microbot-rl/` in a browser.  Walk ran to
   the goal (8.8 mm error, grounded-row gate data present) and Course ran around
   the posts and stopped on the 6 mm platform at 7.42 s.  The only console error
   was a missing `favicon.ico`.  Screenshots: `runs/live_selfcheck.png`,
   `runs/live_selfcheck_course.png`, `runs/course_preview_f890.png`.

2. **Read the plant and fix the task rules.**  `SingleWalkConfig` gives a 0.080 m
   Walk goal, 0.010 m Walk tolerance, 0.05 rad flat-floor press cap, 0.006 m
   Course goal tolerance and 0.55 rad press cap for climbing.  A 0.080 m goal
   sits inside the old +/-10-clipped goal observation; a 0.3-0.8 m task would
   clip it.  Rule adopted: tasks may use the full 0.55 rad press limit, must use
   a 6 mm success radius, must record arm-floor contacts, and have no underside
   height failure (`z_fail_mm = 1e9`).

3. **List candidate one-module tasks.**  Ten tasks were written down: Walk,
   Course, Bridge, Jump, Gauntlet (implemented), plus Precision Park, Step
   Ladder, Bridge Turn, Double Gap and Endurance Gauntlet (roadmap).  The full
   catalogue, geometry, gates and blockers is in
   [`design/TRAINING_TASKS.md`](TRAINING_TASKS.md).

4. **Make long-range control possible without changing Walk.**  `TaskEnv` in
   `microbot_rl/tasks.py` subclasses `SingleWalkEnv` and clips the goal-error
   observation at +/-60 for the long tasks; the Walk/Course env keeps +/-10
   and all physics is identical.  Checked PPO `checkpoints/single_walk_v3.pt`
   (v3) on fresh seeds 400-499: **100/100 reach, 100/100 grounded-row gate,
   9.44 mm mean goal error, 0.219 mm max underside rise, 47.0 contact ticks
   (78.3% of the run)**.  These are the published v3 numbers, so Walk is
   unaffected.

5. **Bridge test.**  Built a 3 mm step, two abutments and a 6 mm deck 36 mm wide
   with `CourseGait(climb_from=0.02)`, which uses a 0.30 rad climbing press.
   Result on seeds 3-12: 10/10 reach, 5.35 mm settled error, 552-649 ticks,
   max |y| on the deck 1.84 mm mean, underside 5.70 mm mean while on the deck.
   The ball is 25 mm wide, so the 36 mm deck leaves 5.5 mm each side; this is
   the width limit found by trial, narrower decks drop a wheelbase of arm tips
   off the edge.

6. **Find out whether a gap hop is physical.**  A symmetric arm sweep with a
   hard press lifts the ball 11-17 mm and moves it about 55 mm.  Initial jumps
   on a narrow launch deck missed because the ~80 mm arm span put the tips in
   the air beside the deck.  Widening the launch deck to 100 mm and the landing
   deck to 110 mm made the tips press on the deck and fixed the launch.  The
   jump sequence is 84 ticks (0.70 s): 24 center, 16 sweep back to yaw -0.8 rad
   with arms raised, 2 press, 30 sweep both arms to +1.2 rad on the deck, 12
   hold.  Peak underside rise is 15.9 mm; the hop is a vault-leap, not free
   flight.

7. **Add precision staging for jumps.**  `FineGait` is a small-stroke closed-loop
   rower that aligns to (x, y, yaw) = (0.110 m, 0, 0) with about 1.5 mm and
   1.5 deg accuracy before the open-loop hop.  This is needed because jump
   landing is sensitive to launch yaw and y offset.  The coarse approach stops
   at 0.100 m, then `FineGait` centers the module on the launch deck.

8. **Choose gap widths from measured clearance.**  With the 84-tick sequence,
   the 10-seed gates pass for both 20 mm and 25 mm gaps.  Jump uses a 25 mm gap
   and Gauntlet uses two 30 mm gaps (the wider 30 mm gaps were already proven in
   the prototype).  For Jump the worst seed clears the lower floor by 6.23 mm
   (mean 6.37 mm) and peaks at 15.9 mm; for Gauntlet worst gap clearances are
   6.62 mm and 6.04 mm.  Arm tips still touch the lower floor inside the gap
   for up to 13 ticks (Jump) and 15 ticks (Gauntlet) during the push.  Therefore
   the gate checks gap clearance (>= 4 mm) and not zero arm contact; the task
   text says "vault-leap with arm contact on the lower floor inside the gap".

9. **Freeze the three task gates and re-test 10 seeds.**  Seeds 3-12, 120 Hz,
   tail 120 ticks:
   - Bridge gate (reach, <=6 mm settle, deck |y| <=10 mm, deck z >=5 mm):
     **10/10**, 5.35 mm, 581 ticks mean, 10.18 mm max zmax.
   - Jump gate (reach, <=6 mm settle, gap min z >=4 mm, zmax >=10 mm):
     **10/10**, 5.43 mm, 625-1986 ticks, 15.89 mm max zmax, 6.37 mm mean gap
     clearance, 8-13 arm-floor ticks in the gap.
   - Gauntlet gate (reach, <=6 mm settle, both gaps >=4 mm, both bridge
     |y| <=12 mm): **10/10**, 5.37 mm, 1619-1915 ticks, 15.91 mm max zmax,
     gap clearances 7.23/6.75 mm, bridge |y| 8.49/5.91 mm, 9-15 arm-floor
     ticks in each gap.
   The Jump tail uses zero action (arms at contact) because a pressed hold
   pushed the landed ball back by 2-4 mm; with zero action settle errors are
   5.22-5.58 mm.  Bridge and Gauntlet keep the gentler `hold_policy` and settle
   at 5.0-5.9 mm.

10. **Integrate into the app and check it.**  Added `microbot_rl/tasks.py`,
    three manifest entries and bridge geometry rendering.  Built all five
    scenes: Walk 1.52 s (PPO, reached, 8.8 mm, 0.065 mm rise), Course 7.44 s
    (reached, 4.9 mm), Bridge 5.60 s (reached, 5.2 mm), Jump 6.53 s (reached,
    5.5 mm), Gauntlet 15.32 s (reached, 5.3 mm).  The browser build is verified
    locally; the live deploy is the last step.

11. **Pick the hardware operating point: tethered bench, not untethered.**  A
    25 mm ball holds 8.18 cm3 and weighs 12.3 g.  Four gearmotors (4.8 g),
    printed parts (5.19 g), sensors/wire/axles (2.0 g) already reach 12.3 g
    with only 0.31 g ballast.  A battery, radio, EPM latches and
    their drivers do not fit in the remaining volume/mass.  Version 0 is
    therefore a **tethered bench module**: power, Pico 2 and motor drivers are
    off-board; the module carries four motors, gears, sensors, magnets and a 12
    conductor tether.  Tether drag is not in the simulation and is an explicit
    test risk.

12. **Size the actuators and gears.**  Four identical **Pololu #2357 26:1
    sub-micro plastic planetary gearmotors** (6D x 16L mm, 1.2 g, 3-6 V,
    2500 rpm no-load at 6 V, 0.1 kg-cm = 9.81 mN m stall at 6 V, 400 mA stall,
    2 mm D shaft) keep one spare part and fit the ball/shoulder volume.  At a
    5 V bench rail with 0.8 A current limit, stall torque is about 8.17 mN m.
    - Yaw: 8T pinion + 12T gear, 1.5 : 1, centre distance 5.0 mm.  A 16T gear
      (2 : 1) needs 6.0 mm centre distance and puts the motor body corner at
      radius 12.04 mm, outside the 11.8 mm ball inner radius.  The 12T choice
      puts the body corner at 11.75 mm and the 8T pinion at 11.72 mm.  Output
      stall is about 9.8 mN m at 80% gear efficiency (sim limit 6 mN m) and
      no-load speed 145 rad/s at 5 V.
    - Pitch: 8T pinion + 23T gear, 2.875 : 1, centre distance 7.75 mm, output
      stall about 18.8 mN m (sim limit 6 mN m), no-load 76 rad/s.
    - The clearance to the shell inner wall is only **0.05-0.08 mm**; this is
      too tight for a blind SLS PA12 fit.  It needs a test print or local
      relief/reaming.  That is a go/no-go check before the full build.

13. **Design the mechanism and 3D print set.**  Coaxial yaw column at the ball
    centre: 2.0 mm OD hollow tube (top 12T gear, +Y gimbal) and 1.1 mm inner
    shaft (bottom 12T gear, -Y gimbal).  The two yaw motors are vertical at
    x = +/-5 mm, one output up, one output down.  Each gimbal carries one pitch
    motor at y = +/-7.75 mm, z = +/-1.1 mm (axis X); the two gimbals are the
    same STL rotated 180 deg about X.  Arms pivot on 2 mm pitch axles at
    z = +/-1.1 mm, so the two arms clear at the centre and each can yaw
    independently; the 23T pitch gear sits inside the ball on the +X side.
    Printed parts (`hardware/build_cad.py`):
    - 8 STL files, 10 printed pieces, units mm: `ball_shell_top`,
      `ball_shell_bottom` (25 mm outer / 23.6 mm inner, equatorial slots and
      tether hole), `chassis_core`, `gimbal` x2 (yaw collar, pitch-motor saddle
      and a 2 mm pitch-axle bearing block), `arm_shell` x2, `gear_pinion_8T`,
      `gear_12T`, `gear_23T`.
    - All 8 STLs are watertight, winding-consistent, single-body solids when
      reloaded from disk (`hardware/cad_report.json`).  Printed PA12 mass is
      5.19 g: shells 1.11 g, chassis 0.25 g, gimbals 0.32 g, arms 3.01 g,
      gears 0.50 g.
    - Fit checks: nominal 16.0 mm motor body corner radius 11.75 mm and pinion
      corner 11.72 mm against 11.8 mm inner radius.  The real Pololu body is
      9.3 + 7.1 = 16.4 mm, which raises these to 11.89 mm and 11.87 mm, i.e.
      0.07-0.09 mm past the nominal inner wall; this needs a test print and
      local relief/reaming.  The pitch motor envelope reaches radius 13.4 mm,
      so the motor ends sit proud of the
      25 mm ball side and are exposed in the ball-to-shoulder neck gap (inside
      the 17.9 mm shoulder width, but no fairing covers them in v0).  Arm shells
      start at y = 12.8 mm and reach the 43.32 mm tip; each arm shell weighs
      1.51 g vs 0.5 g in the sim, so the mass distribution/inertia is different
      even though total mass is balanced to 12.3 g with 0.31 g ballast.
    - Estimated mass: printed 5.19 + motors 4.80 + sensors/axles/wire 2.00 +
      ballast 0.31 = 12.30 g.  Ballast is trimmed to the measured mass.

14. **Choose sensing, wiring and the test gates; record what is still unproven.**
    - Sensors: 4 x TMAG5273 (A1/B1/C1/D1 factory addresses 0x35/0x22/0x78/0x44,
      2.3-3.6 V, one I2C bus) with 1.5 mm diametric magnets on the yaw tube
      ends and pitch axle ends.  Bench carrier: Pico 2 + 2 x Pololu #2130
      DRV8833 dual H-bridge carriers (off-board), 5 V 2 A bench supply with
      0.8 A limit, 0.1 uF per motor, 40 AWG 12-conductor tether.  Pinout and
      wiring are in `hardware/WIRING.md`.
    - Friction targets to measure and feed back into config: PA12 ball shell
      on cast acrylic about 0.08 (PTFE dry film if needed), TPU/silicone arm
      tips about 1.2.  Do not assume these values without a sled/tilt test.
    - Hardware steps after planning: (a) print gear/motor clearance coupon and
      check the 0.05-0.08 mm radial fit; (b) weigh printed parts and adjust
      ballast; (c) measure motor torque/current at 5 V and joint backlash;
      (d) measure floor/shell and tip friction; (e) tether drag sweep;
      (f) run the five tasks in order Walk -> Bridge -> Jump -> Gauntlet.
    - Not done: no print, no bench run, no battery/EPM/radio, no 120 Hz
      closed-loop hardware controller yet, no PPO policy for Bridge/Jump/Gauntlet
      (they are scripted), and no untethered fit.  The simulation still does
      not model rolling/tipping, arm-arm collisions, tether drag or gear
      backlash.

## Decision summary

| Question | Decision | Main evidence |
|---|---|---|
| New tasks | Bridge, Jump, Gauntlet added to live app | 10/10 gates on seeds 3-12 |
| Hop | 84-tick symmetric vault-leap | 6.04-7.37 mm worst gap clearance, 15.9 mm peak |
| Long course | Gauntlet, 0.735 m goal, 2 bridges + 2 gaps | 10/10, 1619-1915 ticks |
| Controller | Scripted gaits for new tasks; PPO unchanged for Walk | no PPO trained for new tasks |
| Hardware v0 | Tethered bench module | battery/radio/EPM do not fit remaining mass/volume |
| Motors/gears | 4 x #2357; yaw 8T:12T 1.5:1, pitch 8T:23T 2.875:1 | body corner 11.75 mm vs 11.8 mm bore; torque > sim limits |
| Print set | 8 STLs / 10 PA12 pieces, 5.19 g | all watertight, single body |
| Open risks | 0.07-0.09 mm radial interference with 16.4 mm motor body; exposed pitch motors; heavy arms; tether drag; untethered not fit | measured / flagged in `hardware/README.md` |
