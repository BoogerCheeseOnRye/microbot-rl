/**
 * three.js stage for the swarm.
 *
 * Owns the scene, the microbot art and playback of a rollout (`scene.json`
 * written by microbot_rl.render.export_scene).  The page around it only calls
 * setScene / play / pause / seek, so the UI has no three.js in it at all.
 *
 * Sim frame: x, y planar with yaw about +z. Here: X = sim x, Z = -sim y, Y up.
 *
 * The microbot is a central ball (the connector; its diameter IS the lattice
 * pitch, 25 mm on the build baseline) with two arms on opposite sides of the
 * ball along local +-Y (three.js local +-Z), i.e. at 90 degrees to the +-X
 * docking faces.  The arms pivot at the ball surface and row on the floor:
 * they are the traction drive, and there are no thruster jets or vertical lift.
 * Each arm is a rounded shoulder, a tapered octagonal prism and a rounded
 * nose, with the film microbot proportions (86.6 mm tip to tip on a 25 mm
 * ball, 3.46 : 1 long to wide).  The mesh proportions match single.py and
 * render.py.
 *
 * Swarm scale: every part is drawn with six InstancedMeshes (ball, bulb,
 * prism, nose, seam, shadow), so the draw call count is constant and the frame
 * cost grows linearly with the number of modules -- one code path for 4 modules
 * or 4000.
 */

let THREE = null;

export async function createStage({ canvas, wrap }) {
  if (!THREE) THREE = await import('./three.module.min.js');

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090d);
  scene.fog = new THREE.Fog(0x07090d, 0.09, 0.6);

  const camera = new THREE.PerspectiveCamera(38, 1, 0.004, 12);

  // No GPU on the hosts this runs on: MSAA off, slightly sub-native buffer.
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  renderer.setPixelRatio(0.9);   // replaced by the area budget in fit()
  if ('outputColorSpace' in renderer) renderer.outputColorSpace = THREE.SRGBColorSpace;

  scene.add(new THREE.HemisphereLight(0xa8c8ff, 0x1a2433, 1.25));
  const key = new THREE.DirectionalLight(0xffffff, 3.2);
  key.position.set(0.25, 0.55, 0.18);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xbfd6ff, 1.0);
  fill.position.set(-0.25, 0.16, 0.3);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0x38e1ff, 1.4);
  rim.position.set(-0.3, 0.2, -0.28);
  scene.add(rim);

  // ground and grid are rebuilt per scene: one grid cell = one ball pitch
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.MeshStandardMaterial({ color: 0x0f1621, roughness: 0.92, metalness: 0.04 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.00002;
  scene.add(ground);
  let grid = null;

  // ---- shared geometry, built once per module size --------------------------
  let geos = null;
  let mats = null;
  let geoSize = 0;

  // All lengths are fractions of the ball diameter `size` (= lattice pitch,
  // 25 mm on the build baseline).  The arm axis is local +-Z here, which is
  // sim local +-Y.  Arms are visual only; hardware folds them inside the ball.
  function buildGeometry(size) {
    // Film microbot proportions at the 25 mm ball: the module is a spindle
    // 3.46 : 1 long to wide (86.6 mm tip to tip).  All values are fractions of
    // the ball diameter and match the plant in single.py.
    const BALL_R = size * 0.500;        // ball radius = half the ball diameter (12.5 mm)
    const BULB_R = size * 0.3572;       // rounded arm shoulder (8.93 mm radius, 17.9 mm across)
    const BULB_OFF = size * 0.5120;     // bulb centre (12.80 mm from centre)
    const ROOT_OFF = size * 0.6432;     // octagonal taper root (16.08 mm)
    const TIP_OFF = size * 1.7328;      // nose tip (43.32 mm; 86.6 mm tip to tip)
    const R0 = size * 0.3640;           // taper half-width at root, corner (9.10 mm; clears floor at contact pitch)
    const R1 = size * 0.1476;           // taper / nose radius (3.69 mm)
    const NOSE_OFF = TIP_OFF - R1;      // nose sphere centre so the tip ends at TIP_OFF
    const SEAM_R = size * 0.3548;       // latch seam ring (8.87 mm)
    const SEAM_OFF = size * 0.5762;     // seam ring at the ball surface (14.41 mm)

    // the prism mesh spans root..nose: its narrow end is at +Z
    const prism = new THREE.CylinderGeometry(R1, R0, NOSE_OFF - ROOT_OFF, 8, 1, false, Math.PI / 8);
    prism.rotateX(Math.PI / 2);
    prism.translate(0, 0, (ROOT_OFF + NOSE_OFF) / 2);

    // torus lies in the XY plane with its axis along Z: ready for the arm axis
    const seam = new THREE.TorusGeometry(SEAM_R, size * 0.0048, 6, 44);

    // rounded nose: a sphere that caps the taper and ends at TIP_OFF
    const nose = new THREE.SphereGeometry(R1, 14, 10);

    geos = {
      ball: new THREE.SphereGeometry(BALL_R, 28, 18),
      bulb: new THREE.SphereGeometry(BULB_R, 20, 14),
      prism,
      nose,
      seam,
      slot: new THREE.SphereGeometry(BALL_R * 0.94, 10, 8),
      shadow: (() => {
        const g = new THREE.CircleGeometry(BALL_R * 1.45, 18);
        g.rotateX(-Math.PI / 2);
        return g;
      })(),
      // low-detail variants for massive swarms (n > 64): ~5x fewer vertices
      lod: {
        ball: new THREE.SphereGeometry(BALL_R, 10, 6),
        bulb: new THREE.SphereGeometry(BULB_R, 8, 6),
        nose: new THREE.SphereGeometry(R1, 6, 4),
        seam: new THREE.TorusGeometry(SEAM_R, size * 0.0048, 3, 12),
        shadow: (() => {
          const g = new THREE.CircleGeometry(BALL_R * 1.45, 8);
          g.rotateX(-Math.PI / 2);
          return g;
        })(),
      },
      BALL_R, BULB_R, BULB_OFF, ROOT_OFF, TIP_OFF, NOSE_OFF, SEAM_OFF,
      R0, R1, SEAM_R, SEAM_T: size * 0.0048,
    };

    // Instance colours multiply a white base colour, so the docked tint can
    // vary per module without a second material or draw call.
    mats = {
      shell: new THREE.MeshPhongMaterial({ color: 0xffffff, specular: 0x2a3a4a, shininess: 22 }),
      arm: new THREE.MeshPhongMaterial({ color: 0xffffff, specular: 0x33475a, shininess: 26 }),
      prism: new THREE.MeshPhongMaterial({ color: 0xffffff, specular: 0x33475a, shininess: 26, flatShading: true }),
      seam: new THREE.MeshBasicMaterial({ color: 0xffffff }),
      slot: new THREE.MeshBasicMaterial({ color: 0x33465c, wireframe: true, transparent: true, opacity: 0.14 }),
      shadow: new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.38, depthWrite: false }),
      // cheap diffuse shading for swarms: software rasteriser spends most of its
      // time per shaded pixel, Lambert has no specular lobe to evaluate
      shellLod: new THREE.MeshLambertMaterial({ color: 0xffffff }),
      armLod: new THREE.MeshLambertMaterial({ color: 0xffffff }),
      prismLod: new THREE.MeshLambertMaterial({ color: 0xffffff, flatShading: true }),
    };
    geoSize = size;
  }

  // ---- state ---------------------------------------------------------------
  let data = null;
  let size = 0.025;
  let height = 0.025;
  let pitch = 0.025;
  let fps = 120;
  let modules = [];        // per-module { ext, stow:[+, -] }
  let inst = null;         // the six InstancedMeshes
  let ghosts = [];
  let index = 0;
  let t = 0;
  let playing = false;
  let speed = 1;
  let loop = true;
  let dirty = true;

  const api = {
    playing: () => playing,
    duration: () => (data ? data.frames.length / fps : 0),
    fps: () => fps,
    index: () => index,
    frames: () => (data ? data.frames.length : 0),
    onFrame: null,
    onState: null,
  };

  // right-handed rotation about +Y, column-major 4x4, with per-axis scale
  function writeTRS(a, o, c, s, tx, ty, tz, sx, sy, sz) {
    a[o] = c * sx; a[o + 1] = 0; a[o + 2] = -s * sx; a[o + 3] = 0;
    a[o + 4] = 0; a[o + 5] = sy; a[o + 6] = 0; a[o + 7] = 0;
    a[o + 8] = s * sz; a[o + 9] = 0; a[o + 10] = c * sz; a[o + 11] = 0;
    a[o + 12] = tx; a[o + 13] = ty; a[o + 14] = tz; a[o + 15] = 1;
  }

  // Arm axis in sim-local coordinates: a fixed downward slope so the nose
  // touches the floor, swept fore/aft by the rowing angle.  `row` is the same
  // for both arms (both tips sweep together like oars), and the slope is
  // solved per slide so an extended arm still reaches the floor instead of
  // floating or digging in.  The returned vector is unit length.
  function armAxis(side, row, slide) {
    const sinT = Math.min(0.35, Math.max(0.05,
      (0.5 * geoSize - geos.R1 - 0.0003) / (geos.TIP_OFF + Math.max(0, slide))));
    const ct = Math.sqrt(Math.max(0, 1 - sinT * sinT));
    const sr = Math.sin(row), cr = Math.cos(row);
    return { ux: -sr * ct, uy: side * cr * ct, uz: -sinT };
  }

  // Exact arm-vs-ball test in sim coordinates for the drawn arm shape at a
  // given slide, retraction factor kk (the mesh scales by kk as it stows) and
  // arm unit axis (ux, uy, uz) in sim-local coordinates.  The arm is a bulb
  // sphere, a cone frustum (the octagonal taper), a nose sphere and the seam
  // torus.  True means the part comes within one ball radius of another
  // module's ball centre.
  function armHitsBall(px, py, yaw, pz, qx, qy, qz, side, slide, kk, ux, uy, uz) {
    if (kk <= 0) return false;
    const dx = qx - px, dy = qy - py, dz = qz - pz;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const lx = c * dx + s * dy;       // local X (docking axis)
    const ly = -s * dx + c * dy;      // local Y (arm base axis)
    const t = lx * ux + ly * uy + dz * uz;   // distance along the arm axis
    const rho = Math.sqrt(Math.max(0, lx * lx + ly * ly + dz * dz - t * t));
    const R = geos.BALL_R;
    let d = geos.BULB_OFF + slide;
    if (Math.hypot(t - d, rho) < R + kk * geos.BULB_R) return true;
    d = geos.TIP_OFF + slide;
    if (Math.hypot(t - d, rho) < R + kk * geos.R1) return true;
    d = geos.SEAM_OFF + slide;
    if (Math.hypot(rho - kk * geos.SEAM_R, t - d) < R + kk * geos.SEAM_T) return true;
    // Frustum: slice at u in [0,1] has axial position a+L*u and radius r0+dr*u.
    // f(u) = axial^2 + max(0, radial gap)^2 is convex; solve its two regions.
    const a = slide + kk * geos.ROOT_OFF;
    const L = kk * (geos.TIP_OFF - geos.ROOT_OFF);
    const r0 = kk * geos.R0, dr = kk * (geos.R1 - geos.R0);
    const uc = dr !== 0 ? (rho - r0) / dr : (rho <= r0 ? 1 : 0);
    let best = Infinity;
    if (uc > 0) {                      // radial gap is zero for u <= uc
      const hi = Math.min(1, uc);
      const u = Math.max(0, Math.min(hi, (t - a) / L));
      const ax = t - (a + L * u);
      best = ax * ax;
    }
    if (uc < 1) {                      // radial gap is positive for u >= uc
      const lo = Math.max(0, uc);
      const u = Math.max(lo, Math.min(1, (L * (t - a) + dr * (rho - r0)) / (L * L + dr * dr)));
      const rad = rho - (r0 + dr * u);
      const ax = t - (a + L * u);
      best = Math.min(best, ax * ax + rad * rad);
    }
    return best < R * R;
  }

  const COL = {
    ballFree: new THREE.Color(0x121824), ballDocked: new THREE.Color(0x111620),
    armFree: new THREE.Color(0x2a3648), armDocked: new THREE.Color(0x131a24),
    seamFree: new THREE.Color(0x1b4b5c), seamDocked: new THREE.Color(0x4fd8f0),
  };
  const ARM_Z = new THREE.Vector3(0, 0, 1);
  const armDir3 = new THREE.Vector3();
  const armPos = new THREE.Vector3();
  const armQuat = new THREE.Quaternion();
  const armScale = new THREE.Vector3();
  const armMat = new THREE.Matrix4();

  function setFrame(i) {
    if (!data) return;
    const last = data.frames.length - 1;
    const k = Math.max(0, Math.min(last, i));
    index = k;
    const f = data.frames[k];
    const n = f.m.length;
    const latched = new Set();
    for (const [a, b] of f.w) { latched.add(a); latched.add(b); }

    // stow targets: an arm stows when a latched neighbour sits along that arm's
    // axis (+-local Y), so arms never pass through a docked neighbour's ball
    const stowT = new Float32Array(2 * n);
    for (const [a, b] of f.w) {
      const pa = f.m[a], pb = f.m[b], za = f.z ? f.z[a] : 0, zb = f.z ? f.z[b] : 0;
      for (const [u, v] of [[a, b], [b, a]]) {
        const pu = f.m[u], pv = f.m[v];
        const zu = f.z ? f.z[u] : 0, zv = f.z ? f.z[v] : 0;
        const dx = pv[0] - pu[0], dy = pv[1] - pu[1], dz = zv - zu;
        const cy = Math.cos(pu[2]), sy = Math.sin(pu[2]);
        const lx = cy * dx + sy * dy;
        const ly = -sy * dx + cy * dy;
        if (Math.abs(lx) < 0.35 * size && Math.abs(dz) < 0.35 * size
            && Math.abs(Math.abs(ly) - pitch) < 0.35 * size) {
          stowT[2 * u + (ly > 0 ? 0 : 1)] = 1;
        }
      }
    }

    const prev = data.frames[Math.max(0, k - 1)];
    const ballArr = inst.ball.instanceMatrix.array;
    const bulbArr = inst.bulb.instanceMatrix.array;
    const prismArr = inst.prism.instanceMatrix.array;
    const noseArr = inst.nose.instanceMatrix.array;
    const seamArr = inst.seam.instanceMatrix.array;
    const shArr = inst.shadow.instanceMatrix.array;
    let colorsDirty = false;
    let firstFill = inst._filled !== n;
    if (firstFill) {
      // colour buffers must exist before the first setColorAt
      inst.ball.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * n), 3);
      for (const key of ['bulb', 'prism', 'nose', 'seam']) {
        inst[key].instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * 2 * n), 3);
      }
      inst._filled = n;
    }

    // Arm collision against the actual ball positions.  For sparse/small
    // scenes (n <= 128) test the exact arm shape against every candidate ball
    // in the 3x3 cell neighbourhood (cell size 3 * size > 2.62 * size reach).
    // For large swarms the exact per-arm test is too costly, so use a
    // conservative LOD with the same no-intersection guarantee: hide both
    // arms whenever any other ball centre lies within the arm's maximum
    // possible reach (TIP_OFF + maxExt + R1 + BALL_R = 2.618 * size, padded
    // to 2.63 * size).  With no ball inside that radius no arm pose can touch
    // a ball.  A 3D spatial hash with cell size 3 * size keeps the check O(n).
    const useExact = n <= 128;
    const cell = size * 3.0;
    const buckets = useExact ? new Map() : null;
    if (buckets) {
      for (let m = 0; m < n; m++) {
        const key = `${Math.floor(f.m[m][0] / cell)},${Math.floor(f.m[m][1] / cell)}`;
        const list = buckets.get(key);
        if (list) list.push(m); else buckets.set(key, [m]);
      }
    }
    const armHits = (m, side, slide, kk, row) => {
      const pm = f.m[m], zm = f.z ? f.z[m] : 0;
      const u = armAxis(side, row, slide);
      const kx = Math.floor(pm[0] / cell), ky = Math.floor(pm[1] / cell);
      for (let bx = kx - 1; bx <= kx + 1; bx++) {
        for (let by = ky - 1; by <= ky + 1; by++) {
          const list = buckets.get(`${bx},${by}`);
          if (!list) continue;
          for (const j of list) {
            if (j === m) continue;
            const pj = f.m[j], zj = f.z ? f.z[j] : 0;
            if (armHitsBall(pm[0], pm[1], pm[2], zm, pj[0], pj[1], zj,
                            side, slide, kk, u.ux, u.uy, u.uz)) return true;
          }
        }
      }
      return false;
    };
    const nearReach2 = Math.pow(size * 2.63, 2);
    const nearKey2 = (ix, iy) => (ix + 16384) * 32768 + (iy + 16384);
    const nearKey3 = (ix, iy, iz) =>
      ((ix + 16384) * 32768 + (iy + 16384)) * 32768 + (iz + 16384);
    let nearBuckets = null;
    let nearFlat = false;
    if (!useExact) {
      // Flat scenes (including the 2-layer stack) only need a 2D hash; tall
      // 3D swarms add the z cell so vertical stacks stay O(n).
      let zLo = Infinity, zHi = -Infinity;
      for (let m = 0; m < n; m++) {
        const zm = f.z ? f.z[m] : 0;
        if (zm < zLo) zLo = zm;
        if (zm > zHi) zHi = zm;
      }
      nearFlat = zHi - zLo <= size * 2.63;
      nearBuckets = new Map();
      for (let m = 0; m < n; m++) {
        const pm = f.m[m], zm = f.z ? f.z[m] : 0;
        const ix = Math.floor(pm[0] / cell), iy = Math.floor(pm[1] / cell);
        const key = nearFlat ? nearKey2(ix, iy) : nearKey3(ix, iy, Math.floor(zm / cell));
        const list = nearBuckets.get(key);
        if (list) list.push(m); else nearBuckets.set(key, [m]);
      }
    }
    const nearAny = (m) => {
      const pm = f.m[m], zm = f.z ? f.z[m] : 0;
      const kx = Math.floor(pm[0] / cell), ky = Math.floor(pm[1] / cell);
      if (nearFlat) {
        for (let bx = kx - 1; bx <= kx + 1; bx++) {
          for (let by = ky - 1; by <= ky + 1; by++) {
            const list = nearBuckets.get(nearKey2(bx, by));
            if (!list) continue;
            for (const j of list) {
              if (j === m) continue;
              const pj = f.m[j], zj = f.z ? f.z[j] : 0;
              const dx = pj[0] - pm[0], dy = pj[1] - pm[1], dz = zj - zm;
              if (dx * dx + dy * dy + dz * dz <= nearReach2) return true;
            }
          }
        }
        return false;
      }
      const kz = Math.floor(zm / cell);
      for (let bx = kx - 1; bx <= kx + 1; bx++) {
        for (let by = ky - 1; by <= ky + 1; by++) {
          for (let bz = kz - 1; bz <= kz + 1; bz++) {
            const list = nearBuckets.get(nearKey3(bx, by, bz));
            if (!list) continue;
            for (const j of list) {
              if (j === m) continue;
              const pj = f.m[j], zj = f.z ? f.z[j] : 0;
              const dx = pj[0] - pm[0], dy = pj[1] - pm[1], dz = zj - zm;
              if (dx * dx + dy * dy + dz * dz <= nearReach2) return true;
            }
          }
        }
      }
      return false;
    };

    const maxExt = size * 0.08;       // legacy visual arm slide (physical scenes use f.d)

    for (let m = 0; m < n; m++) {
      const p = f.m[m];
      const z0 = f.z ? f.z[m] : 0;
      const cy = Math.cos(p[2]), sy = Math.sin(p[2]);
      const cx = p[0], cz = -p[1];
      const yy = z0 + height / 2;

      // ball (the connector)
      writeTRS(ballArr, m * 16, cy, sy, cx, yy, cz, 1, 1, 1);

      // shadow stays on the floor and grows with altitude
      const lift = Math.max(0, z0);
      const sc = 1 + lift * 10;
      writeTRS(shArr, m * 16, 1, 0, cx, 0.00008, cz, sc, 1, sc);

      const on = latched.has(m);
      const cmd = f.a && f.a.length > m ? f.a[m] : null;
      const ax = cmd ? cmd[0] : 0, ay = cmd ? cmd[1] : 0;

      const changed = firstFill || inst._dock[m] !== on;
      if (changed) inst._dock[m] = on;
      if (changed) {
        colorsDirty = true;
        inst.ball.setColorAt(m, on ? COL.ballDocked : COL.ballFree);
        for (let a = 0; a < 2; a++) {
          const idx = 2 * m + a;
          const armCol = on ? COL.armDocked : COL.armFree;
          const seamCol = on ? COL.seamDocked : COL.seamFree;
          inst.bulb.setColorAt(idx, armCol);
          inst.prism.setColorAt(idx, armCol);
          inst.nose.setColorAt(idx, armCol);
          inst.seam.setColorAt(idx, seamCol);
        }
      }

      const state = modules[m];
      if (!state) continue;

      // Arm rowing: arms slope down to the floor and sweep fore/aft together
      // like oars, with a larger stroke when a module is commanded or moving.
      // The collision checks below hide an arm when its actual swept pose
      // touches another ball (for example a docked side neighbour).
      const vx = (p[0] - prev.m[m][0]) * fps;
      const vy = (p[1] - prev.m[m][1]) * fps;
      const vz = (z0 - (prev.z ? prev.z[m] : 0)) * fps;
      const cmdMag = Math.hypot(ax, ay);
      const speed = Math.hypot(vx, vy, vz);
      const effort = Math.min(1, Math.max(0, cmdMag, speed * 10));
      const phase = 2 * Math.PI * (0.8 + 1.4 * effort) * (k / fps) + m * 0.55;
      const wantRow = (0.10 + 0.62 * effort) * Math.sin(phase);
      state.row += (wantRow - state.row) * 0.32;
      const row = state.row;
      const wantExt = (on ? 0.30 : 0.62) + 0.10 * effort * Math.sin(phase + 1.1);
      state.ext += (wantExt - state.ext) * 0.22;
      const nominalSlide = state.ext * maxExt;
      const hideNear = nearBuckets ? nearAny(m) : false;

      const physDirs = f.d && f.d[m] ? f.d[m] : null;
      for (let a = 0; a < 2; a++) {
        const side = a === 0 ? 1 : -1;          // sim local y sign
        const idx = 2 * m + a;
        if (physDirs) {
          // Real arm direction from the MuJoCo plant, in sim coordinates (x, y, z).
          const sv = physDirs[a];
          const dirx = sv[0], diry = sv[2], dirz = -sv[1];
          armDir3.set(dirx, diry, dirz);
          armQuat.setFromUnitVectors(ARM_Z, armDir3);
          const put = (arr, base) => {
            armPos.set(cx + dirx * base, yy + diry * base, cz + dirz * base);
            armScale.set(1, 1, 1);
            armMat.compose(armPos, armQuat, armScale);
            armMat.toArray(arr, idx * 16);
          };
          put(bulbArr, geos.BULB_OFF);
          put(prismArr, 0);
          put(noseArr, geos.NOSE_OFF);
          put(seamArr, geos.SEAM_OFF);
          continue;
        }
        let wantStow = hideNear ? 1 : stowT[idx];
        if (useExact && !wantStow && armHits(m, side, nominalSlide, 1, row)) wantStow = 1;
        state.stow[a] += (wantStow - state.stow[a]) * 0.3;
        let kk = Math.max(0, 1 - state.stow[a]);
        let slide = state.ext * maxExt * kk;
        if (useExact) {
          if (kk > 0 && armHits(m, side, slide, kk, row)) {
            state.stow[a] = 1;
            kk = 0;
            slide = 0;
          }
        } else if (hideNear) {
          // Large-swarm LOD: a ball is inside the arm's reach, so snap the arm
          // fully stowed rather than showing it while retracting.
          state.stow[a] = 1;
          kk = 0;
          slide = 0;
        }
        // Arm axis in three.js space: sim-local (ux, uy, uz) -> local
        // (ux, uz, -uy), then rotated by the module yaw about three.js Y.
        const u = armAxis(side, row, slide);
        const dirx = cy * u.ux - sy * u.uy;
        const diry = u.uz;
        const dirz = -sy * u.ux - cy * u.uy;
        armDir3.set(dirx, diry, dirz);
        armQuat.setFromUnitVectors(ARM_Z, armDir3);
        const put = (arr, base) => {
          const d = base + slide;
          armPos.set(cx + dirx * d, yy + diry * d, cz + dirz * d);
          armScale.set(kk, kk, kk);
          armMat.compose(armPos, armQuat, armScale);
          armMat.toArray(arr, idx * 16);
        };
        put(bulbArr, geos.BULB_OFF);
        put(prismArr, slide);        // prism follows slide so no gap opens at the nose
        put(noseArr, geos.NOSE_OFF);
        put(seamArr, geos.SEAM_OFF);
      }
    }

      for (const key of ['ball', 'bulb', 'prism', 'nose', 'seam', 'shadow']) {
        inst[key].instanceMatrix.needsUpdate = true;
      }
    if (colorsDirty) {
      for (const key of ['ball', 'bulb', 'prism', 'nose', 'seam']) {
        inst[key].instanceColor.needsUpdate = true;
      }
    }
    dirty = true;
    if (api.onFrame) api.onFrame(k, f, data);
  }

  function clearScene() {
    if (inst) {
      for (const key of ['ball', 'bulb', 'prism', 'nose', 'seam', 'shadow']) scene.remove(inst[key]);
      inst = null;
    }
    for (const g of ghosts) scene.remove(g);
    if (grid) { scene.remove(grid); grid = null; }
    modules = [];
    ghosts = [];
  }

  function setScene(next) {
    clearScene();
    data = next;
    size = data.module_size || 0.025;
    height = data.module_height || size;
    pitch = data.pitch || size;
    fps = data.fps || 120;
    if (!geos || Math.abs(geoSize - size) > 1e-9) buildGeometry(size);

    // ground: 96 grid cells of one ball pitch each
    const groundSize = 96 * pitch;
    ground.scale.set(groundSize, groundSize, 1);
    grid = new THREE.GridHelper(groundSize, 96, 0x2a3b4f, 0x18222e);
    grid.material.transparent = true;
    grid.material.opacity = 0.6;
    grid.position.y = 0.00002;
    scene.add(grid);

    for (const target of data.targets) {
      const g = new THREE.Mesh(geos.slot, mats.slot);
      g.position.set(target[0], (target[2] || 0) + height / 2, -target[1]);
      g.rotation.y = target[3] || 0;
      scene.add(g);
      ghosts.push(g);
    }

    // static course geometry: corner posts and stair steps (boxes in sim coords)
    const postMat = new THREE.MeshPhongMaterial({ color: 0x4b6f8f, specular: 0x3a5268, shininess: 20 });
    const stepLowMat = new THREE.MeshPhongMaterial({ color: 0x3a6182, specular: 0x2a445c, shininess: 14 });
    const stepHighMat = new THREE.MeshPhongMaterial({ color: 0x223a52, specular: 0x22384c, shininess: 12 });
    for (const b of (data.boxes || [])) {
      const [px, py, pz] = b.pos, [sx, sy, sz] = b.size;
      const mat = b.kind === 'step' ? (2 * sz <= 0.0045 ? stepLowMat : stepHighMat) : postMat;
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(2 * sx, 2 * sz, 2 * sy),
        mat
      );
      mesh.position.set(px, pz, -py);
      scene.add(mesh);
      ghosts.push(mesh);
    }

    const n = data.frames[0].m.length;
    const mk = (geom, mat, count) => {
      const m = new THREE.InstancedMesh(geom, mat, Math.max(1, count));
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage || 35048);
      m.frustumCulled = false;
      scene.add(m);
      return m;
    };
    const big = n > 64;
    const g = big ? geos.lod : geos;
    inst = {
      ball: mk(g.ball, big ? mats.shellLod : mats.shell, n),
      bulb: mk(g.bulb, big ? mats.armLod : mats.arm, 2 * n),
      prism: mk(geos.prism, big ? mats.prismLod : mats.prism, 2 * n),
      nose: mk(g.nose, big ? mats.armLod : mats.arm, 2 * n),
      seam: mk(g.seam, mats.seam, 2 * n),
      shadow: mk(g.shadow, mats.shadow, n),
      _filled: 0,
      _dock: new Array(n).fill(null),
    };
    modules = Array.from({ length: n }, () => ({ ext: 0.6, stow: [0, 0], row: 0 }));

    // frame the action, not the whole grid
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const fr of data.frames) {
      for (const p of fr.m) {
        x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]);
        y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
      }
    }
    for (const target of data.targets) {
      x0 = Math.min(x0, target[0]); x1 = Math.max(x1, target[0]);
      y0 = Math.min(y0, target[1]); y1 = Math.max(y1, target[1]);
    }
    for (const b of (data.boxes || [])) {
      const [px, py] = b.pos, [sx, sy] = b.size;
      x0 = Math.min(x0, px - sx); x1 = Math.max(x1, px + sx);
      y0 = Math.min(y0, py - sy); y1 = Math.max(y1, py + sy);
    }
    const span = Math.max(x1 - x0, y1 - y0, size);
    // the arm tips reach 1.73 ball diameters from a module centre each way
    lookAt.set((x0 + x1) / 2, Math.max(size * 0.6, (data.boxes && data.boxes.length ? 0.012 : size * 0.6)), -(y0 + y1) / 2);
    radius = Math.min(3.0, Math.max(0.045, span * 1.25 + geos.TIP_OFF * 1.75));
    scene.fog.near = radius * 0.85;
    scene.fog.far = radius * 5.5;
    t = 0;
    setFrame(0);
    fit();
  }

  // ---- camera --------------------------------------------------------------
  let az = 1.15;   // default view looks across the arms so both are visible
  let el = 0.48;
  let radius = 0.12;
  const lookAt = new THREE.Vector3(0, 0.008, 0);

  function fit() {
    const w = wrap.clientWidth || 800;
    const h = wrap.clientHeight || 600;
    // software rasteriser: keep the drawing buffer near 0.4 MP whatever the panel
    // size, so a 1440 px window does not cost 4x the frame time of a small one
    const scale = Math.min(0.95, Math.sqrt(220000 / (w * h)));
    renderer.setPixelRatio(scale);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    dirty = true;
  }
  new ResizeObserver(fit).observe(wrap);

  function updateCamera() {
    camera.position.set(
      lookAt.x + Math.sin(az) * Math.cos(el) * radius,
      lookAt.y + Math.sin(el) * radius,
      lookAt.z + Math.cos(az) * Math.cos(el) * radius
    );
    camera.lookAt(lookAt);
  }

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointerup', (e) => {
    dragging = false;
    try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    az -= (e.clientX - lastX) * 0.008;
    el = Math.min(1.35, Math.max(0.08, el + (e.clientY - lastY) * 0.006));
    lastX = e.clientX; lastY = e.clientY;
    dirty = true;
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    radius = Math.min(3.0, Math.max(0.02, radius * (1 + Math.sign(e.deltaY) * 0.08)));
    dirty = true;
  }, { passive: false });

  // ---- playback ------------------------------------------------------------
  let last = performance.now();
  let lastDraw = 0;

  function tick(now) {
    requestAnimationFrame(tick);
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;

    if (playing && data) {
      t += dt * speed;
      const lastIdx = data.frames.length - 1;
      const idx = Math.floor(t * fps);
      if (idx > lastIdx) {
        if (loop) { t = 0; setFrame(0); }
        else { t = lastIdx / fps; setFrame(lastIdx); pause(); }
      } else if (idx !== index) {
        setFrame(idx);
      }
    }

    updateCamera();
    if (!playing && !dirty) return;
    if (now - lastDraw < 16) return;
    lastDraw = now;
    dirty = false;
    renderer.render(scene, camera);
  }

  function play() {
    if (!data) return;
    if (index >= data.frames.length - 1 && !loop) { t = 0; setFrame(0); }
    playing = true;
    if (api.onState) api.onState(true);
  }
  function pause() {
    playing = false;
    dirty = true;
    if (api.onState) api.onState(false);
  }
  api.play = play;
  api.pause = pause;
  api.toggle = () => (playing ? pause() : play());
  api.restart = () => { t = 0; setFrame(0); play(); };
  api.seek = (i) => { t = i / fps; setFrame(i); };
  api.setSpeed = (s) => { speed = s; };
  api.setLoop = (b) => { loop = b; };
  api.setScene = setScene;

  requestAnimationFrame(tick);
  return api;
}
