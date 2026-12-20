# v0 bench wiring (tethered)

Status: wiring design only.  Nothing here has been powered or tested yet.

## Block diagram

    bench USB (logic) ---> Raspberry Pi Pico 2 --- I2C0 ---> 4 x TMAG5273 in module
                                  |  |  |  |
                                  |  |  |  +-- 4 x PWM pairs --> 2 x DRV8833 ---> 4 motors
                                  |  |  +----- nSLEEP (optional)
                                  +--+-------- common GND with bench supply
    5 V 2 A bench supply (limit 0.8 A) ---> DRV8833 VIN (both carriers)

- The Pico 2, both DRV8833 carriers and the bench supply are **off-board** on
  the bench; only the motors, sensors, magnets and a 12-conductor 40 AWG
  tether are on the module.
- Pico 2 logic power comes from USB.  **Tie the Pico GND to the bench-supply
  GND.**  Do not feed the bench 5 V into the Pico VBUS pin at the same time.
- Both DRV8833 carriers get VIN from the same 5.0 V bench rail.  The carrier
  has reverse-voltage protection and its nSLEEP pin is pulled high on the
  board, so it is enabled if left open.
- Add 10 uF across VIN/GND at each carrier and 0.1 uF across each motor pair
  at the driver end.  Twist each motor pair in the tether.

## Pico 2 pin map

| Pico pin | GPIO | Function | Connects to |
|---|---|---|---|
| 6 | GP4 | I2C0 SDA | SDA of all 4 TMAG5273 (4.7 kOhm pull-up to 3V3 if not already on the carriers) |
| 7 | GP5 | I2C0 SCL | SCL of all 4 TMAG5273 (4.7 kOhm pull-up to 3V3 if needed) |
| 9 | GP6 | PWM | DRV8833 #1 AIN1 - yaw +Y motor |
| 10 | GP7 | PWM | DRV8833 #1 AIN2 - yaw +Y motor |
| 11 | GP8 | PWM | DRV8833 #1 BIN1 - yaw -Y motor |
| 12 | GP9 | PWM | DRV8833 #1 BIN2 - yaw -Y motor |
| 14 | GP10 | PWM | DRV8833 #2 AIN1 - pitch +Y motor |
| 15 | GP11 | PWM | DRV8833 #2 AIN2 - pitch +Y motor |
| 16 | GP12 | PWM | DRV8833 #2 BIN1 - pitch -Y motor |
| 17 | GP13 | PWM | DRV8833 #2 BIN2 - pitch -Y motor |
| 19 | GP14 | output | DRV8833 #1 nSLEEP (optional; tie high or leave carrier pull-up) |
| 20 | GP15 | output | DRV8833 #2 nSLEEP (optional) |
| 36 | 3V3(OUT) | 3.3 V | sensor VCC and pull-ups |
| 3, 8, 13, 18, 23, 28, 33, 38 | GND | ground | bench supply GND, sensor GND, driver GND |
| 40 | VBUS | 5 V from USB | do not connect to bench 5 V |

GPIO numbering follows the 40-pin Pico 2 header.  GP16/GP17 are free for
optional nFAULT inputs (open-drain, need 10 kOhm pull-ups); GP20/GP21 are free
for a UART service port.

## Tether (12 conductors)

| Pair / wire | Signal | Module end |
|---|---|---|
| 1-2 | yaw +Y motor + / - | top yaw motor at x = +5 mm |
| 3-4 | yaw -Y motor + / - | bottom-output yaw motor at x = -5 mm |
| 5-6 | pitch +Y motor + / - | motor at y = +7.75, z = +1.1 mm |
| 7-8 | pitch -Y motor + / - | motor at y = -7.75, z = -1.1 mm |
| 9 | 3V3 | sensor VCC |
| 10 | GND | sensor GND |
| 11 | SDA | I2C0 SDA |
| 12 | SCL | I2C0 SCL |

## Motors and directions

- All four motors are Pololu #2357 (26:1, 2 mm D shaft).  The printed 8T pinion
  has a round 2.1 mm bore in v0; press it on the D shaft with a drop of cyanoacrylate
  or add a flat/D-bore before running high torque.
- DRV8833 control: IN1=1, IN2=0 = forward; 0/1 = reverse; 0/0 = coast;
  1/1 = brake.  Use 20 kHz PWM on the IN pins.  Sign conventions are fixed in
  software after the first powered test, not assumed here.
- Yaw: top 12T gear on the 2.0 mm outer tube meshes with the x=+5 mm motor
  pinion (output up); bottom 12T gear on the 2.0 mm sleeve over the 1.1 mm
  shaft meshes with the x=-5 mm motor pinion (output down).
- Pitch: each motor pinion (8T) meshes with a 23T gear on the arm's 2 mm pitch
  axle at x = +8.1 to +9.7 mm.  The arm clamp sits between x = -1.8 and +1.8 mm;
  the gimbal has an axle bearing block at x = +2.4 to +4.2 mm.
- Recommended joint targets to reproduce the sim: yaw +/-1.4 rad, pitch -0.55
  to +0.7 rad, pitch rate and yaw rate limited in software; start with a
  current limit of 0.8 A on the bench supply.

## Sensors

- Four TMAG5273 devices sit on one I2C0 bus at distinct factory addresses:
  A1 = 0x35, B1 = 0x22, C1 = 0x78, D1 = 0x44.  All four are the +/-40 mT A/B/C/D-1
  variant.  Supply 2.3-3.6 V (use 3V3).
- Magnets: 1.5 mm diameter x 1 mm diametric NdFeB, one on the top end of the
  outer yaw tube, one on the bottom end of the inner yaw shaft, and one on the
  +X end of each pitch axle.  Sensor air gap 0.5-1.5 mm, sensitive axes
  perpendicular to the rotation axis; angle = atan2 of the two in-plane field
  components, after per-joint zero/offset calibration.
- Sample all four sensors at 120 Hz (I2C 400 kHz; configure continuous
  conversion or trigger each read).  Print raw angle vs protractor at 0, 25,
  50, 75 and 100% of each joint range before closing the loop.
- Sensor carriers and mounts are **not** in the STL set; v0 uses trimmed
  off-the-shelf boards or a small hand-wired perfboard tied to the chassis.

## Power budget and first power-up

- Motor stall current at 6 V is 400 mA; at 5 V it is about 330 mA per motor.
  Sustained rowing in the simulation uses 6 mN m joint torque: about 200 mA
  per active yaw motor and 105 mA per active pitch motor at 5 V (rough
  estimate, 80% gear efficiency).  A hop drives all four motors hard and can
  exceed the 0.8 A supply limit.
- First power-up sequence: (1) no motors connected, check 3V3 and I2C reads;
  (2) one motor at a time at 0.2 A limit, find the sign and zero angle;
  (3) both arms free, run slow sine sweeps; (4) set 0.8 A limit and run Walk;
  if the supply current-limits during the hop, raise to 1.2 A only for the
  0.7 s hop and check motor temperature.
- Emergency stop: a serial command or Ctrl-C on the Pico host must drive all
  IN pins low (coast) and drop nSLEEP low.  Do not leave a stalled motor
  powered: the motor coils can overheat in seconds.
