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
 * pitch, 12.6 mm) with two arms on opposite sides of the ball along local +-Y
 * (three.js local +-Z), i.e. at 90 degrees to the +-X docking faces.  Each arm
 * is a bulb seated in the ball, a tapered octagonal prism 50% longer than the
 * old shard arm, and a rounded nose.  The mesh proportions match render.py.
 *
 * Swarm scale: every part is drawn with six InstancedMeshes (ball, bulb,
 * prism, nose, seam, shadow) plus a small pool of face discs, so the draw call
 * count is constant and the frame cost grows linearly with the number of
 * modules -- one code path for 4 modules or 4000.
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
  ground.position.y = -0.0002;
  scene.add(ground);
  let grid = null;

  // ---- shared geometry, built once per module size --------------------------
  let geos = null;
  let mats = null;
  let geoSize = 0;

  // The lead bot of a docked group wears a face disc on the ball, like the
  // printed heads: a yellow happy face or a red angry one.  Drawn on a canvas
  // so the page stays image-free.
  function faceTexture(kind) {
    const c = document.createElement('canvas');
    c.width = c.height = 256;
    const g = c.getContext('2d');
    const angry = kind === 'angry';
    g.fillStyle = '#0a0b0e';
    g.fillRect(0, 0, 256, 256);
    g.beginPath();
    g.arc(128, 128, 112, 0, Math.PI * 2);
    g.fillStyle = angry ? '#e23a22' : '#f4d21e';
    g.fill();

    // eyes
    const ex = [98, 160];
    const ey = angry ? 104 : 98;
    for (let k = 0; k < 2; k++) {
      g.beginPath();
      g.arc(ex[k], ey, angry ? 23 : 26, 0, Math.PI * 2);
      g.fillStyle = '#ffffff';
      g.fill();
      g.lineWidth = 9;
      g.strokeStyle = '#0a0b0e';
      g.stroke();
      g.beginPath();
      g.arc(ex[k] + (angry ? (k ? -5 : 5) : (k ? -4 : 4)), ey + 2, 8, 0, Math.PI * 2);
      g.fillStyle = '#0a0b0e';
      g.fill();
    }
    if (angry) {
      // brows cut down towards the nose
      g.strokeStyle = '#0a0b0e';
      g.lineWidth = 11;
      g.lineCap = 'round';
      g.beginPath();
      g.moveTo(70, 76); g.lineTo(118, 95);
      g.moveTo(186, 76); g.lineTo(138, 95);
      g.stroke();
    }

    // open grin: black inside, white teeth
    const mouth = () => {
      g.beginPath();
      if (angry) {
        g.moveTo(64, 146);
        g.quadraticCurveTo(128, 132, 192, 146);
        g.quadraticCurveTo(186, 204, 128, 206);
        g.quadraticCurveTo(70, 204, 64, 146);
      } else {
        g.moveTo(64, 138);
        g.quadraticCurveTo(128, 152, 192, 138);
        g.quadraticCurveTo(180, 212, 128, 212);
        g.quadraticCurveTo(76, 212, 64, 138);
      }
      g.closePath();
    };
    mouth();
    g.fillStyle = '#0a0b0e';
    g.fill();
    g.save();
    mouth();
    g.clip();
    g.fillStyle = '#ffffff';
    if (angry) {
      // sharp fangs from top and bottom
      for (const [x, y, w, h] of [[80, 142, 24, 28], [110, 138, 24, 26], [142, 138, 24, 26], [170, 142, 24, 28]]) {
        g.beginPath(); g.moveTo(x, y); g.lineTo(x + w, y); g.lineTo(x + w / 2, y + h); g.closePath(); g.fill();
      }
      for (const [x, y, w, h] of [[72, 208, 26, -26], [104, 210, 26, -26], [138, 210, 26, -26], [168, 208, 26, -26]]) {
        g.beginPath(); g.moveTo(x, y); g.lineTo(x + w, y); g.lineTo(x + w / 2, y + h); g.closePath(); g.fill();
      }
    } else {
      // two rows of round white teeth
      for (let k = 0; k < 5; k++) {
        g.beginPath(); g.ellipse(80 + k * 21, 154, 9, 13, 0, 0, Math.PI * 2); g.fill();
      }
      for (let k = 0; k < 4; k++) {
        g.beginPath(); g.ellipse(91 + k * 21, 184, 8, 12, 0, 0, Math.PI * 2); g.fill();
      }
    }
    g.restore();

    const tex = new THREE.CanvasTexture(c);
    if ('colorSpace' in tex) tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  // A flat disc mapped onto a ball of radius ballR, so the face hugs the sphere.
  // Sits 5% proud of the ball, like the glued-in face insert on the printed head.
  function faceGeometry(ballR, rFace) {
    const g = new THREE.CircleGeometry(rFace, 44);
    g.rotateX(-Math.PI / 2);
    const R = ballR * 1.05;
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), z = pos.getZ(i);
      pos.setY(i, Math.sqrt(Math.max(0, R * R - x * x - z * z)));
    }
    pos.needsUpdate = true;
    g.computeVertexNormals();
    return g;
  }

  // All lengths are fractions of the ball diameter `size` (= lattice pitch,
  // 12.6 mm).  The arm axis is local +-Z here, which is sim local +-Y.
  function buildGeometry(size) {
    const BALL_R = size * 0.500;        // ball radius = half the ball diameter
    const BULB_R = size * 0.357;        // rounded arm base (4.5 mm)
    const BULB_OFF = size * 0.512;      // bulb centre (6.45 mm from centre)
    const ROOT_OFF = size * 0.643;      // octagonal taper root (8.1 mm)
    const TIP_OFF = size * 1.732;       // nose centre / arm tip (21.83 mm: 1.5x)
    const R0 = size * 0.381;            // taper half-width at root, corner
    const R1 = size * 0.148;            // taper half-width at tip, corner
    const P_LEN = (TIP_OFF - ROOT_OFF) / 0.5;   // taper runs root -> tip
    const SEAM_R = size * 0.355;        // latch seam ring
    const SEAM_OFF = size * 0.576;

    // the prism mesh spans root..tip: its narrow end is at +Z
    const prism = new THREE.CylinderGeometry(R1, R0, TIP_OFF - ROOT_OFF, 8, 1, false, Math.PI / 8);
    prism.rotateX(Math.PI / 2);
    prism.translate(0, 0, (ROOT_OFF + TIP_OFF) / 2);

    // torus lies in the XY plane with its axis along Z: ready for the arm axis
    const seam = new THREE.TorusGeometry(SEAM_R, size * 0.0095, 6, 44);

    // nose is a slightly flattened sphere (old art: nose.scale.x = 0.62)
    const nose = new THREE.SphereGeometry(R1, 12, 8);
    nose.scale(1, 1, 0.62);

    geos = {
      ball: new THREE.SphereGeometry(BALL_R, 28, 18),
      bulb: new THREE.SphereGeometry(BULB_R, 20, 14),
      prism,
      nose,
      seam,
      face: faceGeometry(BALL_R, BALL_R * 0.68),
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
        nose: (() => {
          const g = new THREE.SphereGeometry(R1, 6, 4);
          g.scale(1, 1, 0.62);
          return g;
        })(),
        seam: new THREE.TorusGeometry(SEAM_R, size * 0.0095, 3, 12),
        shadow: (() => {
          const g = new THREE.CircleGeometry(BALL_R * 1.45, 8);
          g.rotateX(-Math.PI / 2);
          return g;
        })(),
      },
      BALL_R, BULB_OFF, ROOT_OFF, TIP_OFF, SEAM_OFF,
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
      faceHappy: new THREE.MeshBasicMaterial({ map: faceTexture('happy'), toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
      faceAngry: new THREE.MeshBasicMaterial({ map: faceTexture('angry'), toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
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
  let size = 0.0126;
  let height = 0.0126;
  let pitch = 0.0126;
  let fps = 120;
  let modules = [];        // per-module { ext, stow:[+, -] }
  let inst = null;         // the six InstancedMeshes
  let ghosts = [];
  let faces = [];          // face disc pool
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

  const COL = {
    ballFree: new THREE.Color(0x0a0b0e), ballDocked: new THREE.Color(0x111620),
    armFree: new THREE.Color(0x0b0d11), armDocked: new THREE.Color(0x131a24),
    seamFree: new THREE.Color(0x0e2730), seamDocked: new THREE.Color(0x4fd8f0),
  };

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

    // each docked group gets one face on its lead bot: the end of the chain with
    // the highest index.  First group yellow happy, second group red angry.
    const adj = new Map();
    for (const [a, b] of f.w) {
      if (!adj.has(a)) adj.set(a, []);
      if (!adj.has(b)) adj.set(b, []);
      adj.get(a).push(b);
      adj.get(b).push(a);
    }
    const facesFor = new Map();
    const seen = new Set();
    let groupNo = 0;
    for (const start of [...adj.keys()].sort((a, b) => a - b)) {
      if (seen.has(start)) continue;
      const comp = [];
      const stack = [start];
      while (stack.length) {
        const x = stack.pop();
        if (seen.has(x)) continue;
        seen.add(x);
        comp.push(x);
        for (const y of adj.get(x)) stack.push(y);
      }
      const ends = comp.filter((x) => adj.get(x).length === 1);
      facesFor.set(Math.max(...(ends.length ? ends : comp)), groupNo % 2);
      groupNo++;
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

    const maxExt = size * 0.238;      // 3 mm slide on a 12.6 mm ball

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
      writeTRS(shArr, m * 16, 1, 0, cx, 0.0005, cz, sc, 1, sc);

      const on = latched.has(m);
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

      const faceKind = facesFor.get(m);
      if (faceKind !== undefined && inst._faceSlot !== undefined) {
        // faces are placed after the loop into the pool
      }
      const state = modules[m];
      if (!state) continue;

      // articulation: a moving free bot slides its arms out; a docked one pulls
      // them in, and a docked arm at a neighbour's axis stows away completely
      const vx = (p[0] - prev.m[m][0]) * fps;
      const vy = (p[1] - prev.m[m][1]) * fps;
      const vz = (z0 - (prev.z ? prev.z[m] : 0)) * fps;
      const motion = Math.hypot(vx, vy) + Math.abs(vz);
      const wantExt = on ? 0.06 : Math.min(1, 0.62 + motion * 4);
      state.ext += (wantExt - state.ext) * 0.22;

      for (let a = 0; a < 2; a++) {
        const side = a === 0 ? 1 : -1;          // sim local y sign
        const idx = 2 * m + a;
        const wantStow = stowT[idx];
        state.stow[a] += (wantStow - state.stow[a]) * 0.3;
        const kk = Math.max(0, 1 - state.stow[a]);
        const slide = state.ext * maxExt * (1 - state.stow[a]);
        // arm axis in three.js local space is -side along Z
        const dirx = -side * sy, dirz = -side * cy;

        const put = (arr, base, c, s, szScale) => {
          const d = base + slide;
          writeTRS(arr, idx * 16, c, s, cx + dirx * d, yy, cz + dirz * d, kk, kk, kk * szScale);
        };
        put(bulbArr, geos.BULB_OFF, cy, sy, 1);
        // prism and nose point their narrow end outwards: flip 180 deg for +Y
        const fc = side > 0 ? -cy : cy;
        const fs = side > 0 ? -sy : sy;
        put(prismArr, 0, fc, fs, 1);            // geometry already sits at root..tip
        put(noseArr, geos.TIP_OFF, fc, fs, 1);  // nose mesh is pre-flattened
        put(seamArr, geos.SEAM_OFF, cy, sy, 1);
      }
    }

    // face discs: one per docked group, from a small pool
    let used = 0;
    for (const [m, kind] of facesFor) {
      if (used >= faces.length) break;
      const p = f.m[m];
      const z0 = f.z ? f.z[m] : 0;
      const mesh = faces[used++];
      mesh.visible = true;
      mesh.material = kind === 0 ? mats.faceHappy : mats.faceAngry;
      mesh.position.set(p[0], z0 + height / 2, -p[1]);
      mesh.rotation.y = p[2];
    }
    for (let j = used; j < faces.length; j++) faces[j].visible = false;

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
    for (const f of faces) scene.remove(f);
    if (grid) { scene.remove(grid); grid = null; }
    modules = [];
    ghosts = [];
    faces = [];
  }

  function setScene(next) {
    clearScene();
    data = next;
    size = data.module_size || 0.0126;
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
    scene.add(grid);

    for (const target of data.targets) {
      const g = new THREE.Mesh(geos.slot, mats.slot);
      g.position.set(target[0], (target[2] || 0) + height / 2, -target[1]);
      g.rotation.y = target[3] || 0;
      scene.add(g);
      ghosts.push(g);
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
    modules = Array.from({ length: n }, () => ({ ext: 0.6, stow: [0, 0] }));

    // face disc pool: enough for a handful of docked groups, reused per frame
    const pool = Math.min(8, Math.max(2, n));
    for (let j = 0; j < pool; j++) {
      const fm = new THREE.Mesh(geos.face, mats.faceHappy);
      fm.visible = false;
      scene.add(fm);
      faces.push(fm);
    }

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
    const span = Math.max(x1 - x0, y1 - y0, size);
    // the arm tips reach 1.73 ball diameters from a module centre
    lookAt.set((x0 + x1) / 2, size * 0.6, -(y0 + y1) / 2);
    radius = Math.min(3.0, Math.max(0.045, span * 1.35 + size * 2.9));
    scene.fog.near = radius * 0.85;
    scene.fog.far = radius * 5.5;
    t = 0;
    setFrame(0);
    fit();
  }

  // ---- camera --------------------------------------------------------------
  let az = 0.72;
  let el = 0.52;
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
