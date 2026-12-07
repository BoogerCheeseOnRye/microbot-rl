/**
 * three.js stage for the swarm.
 *
 * Owns the scene, the microbot mesh and playback of a rollout (`scene.json`
 * written by microbot_rl.render.export_scene).  The page around it only calls
 * setScene / play / pause / seek, so the UI has no three.js in it at all.
 *
 * Sim frame: x, y planar with yaw about +z. Here: X = sim x, Z = -sim y, Y up.
 */

let THREE = null;

export async function createStage({ canvas, wrap }) {
  if (!THREE) THREE = await import('./three.module.min.js');

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090d);
  scene.fog = new THREE.Fog(0x07090d, 0.9, 2.4);

  const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 8);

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

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(1.6, 1.6),
    new THREE.MeshStandardMaterial({ color: 0x0f1621, roughness: 0.92, metalness: 0.04 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.0005;
  scene.add(ground);

  const grid = new THREE.GridHelper(1.2, 48, 0x2a3b4f, 0x18222e);
  grid.material.transparent = true;
  grid.material.opacity = 0.75;
  scene.add(grid);

  // ---- shared geometry, built once -----------------------------------------
  // A ball in the middle with a tapered octagonal prism on two opposite sides.
  // Proportions measured off the film still of Hiro's bot in the dish: a slim
  // spindle, ~2.4:1 length to width, ball widest at the centre.  Everything
  // stays inside the 30 mm collision box.
  let geos = null;
  let mats = null;

  function buildGeometry(size) {
    const HALF = size * 0.5;
    const BALL_R = size * 0.21;
    const R0 = size * 0.185;
    const R1 = size * 0.110;
    const P0 = Math.sqrt(BALL_R * BALL_R - R0 * R0);
    const P1 = HALF * 0.97;
    const P_LEN = P1 - P0;

    const seam = new THREE.TorusGeometry(R0 * 1.02, size * 0.005, 8, 48);
    seam.rotateX(Math.PI / 2);
    seam.rotateY(Math.PI / 2);

    geos = {
      ball: new THREE.SphereGeometry(BALL_R, 24, 16),
      prism: new THREE.CylinderGeometry(R1, R0, P_LEN, 8, 1, false, Math.PI / 8),
      cap: new THREE.SphereGeometry(R1, 12, 8),
      collar: new THREE.CylinderGeometry(R0 * 1.04, R0 * 1.04, size * 0.030, 8, 1, false, Math.PI / 8),
      seam,
      slot: new THREE.SphereGeometry(BALL_R * 0.94, 10, 8),
      // soft contact shadow so a resting bot reads as planted, not hovering
      shadow: new THREE.CircleGeometry(BALL_R * 1.45, 18),
      P0, P1, P_LEN,
    };

    // matte black, the way the bots read on screen
    mats = {
      // Phong, not PBR: with no GPU the standard material's per-pixel BRDF is the
      // single most expensive thing in the scene, and matte black bots do not need it
      shell: new THREE.MeshPhongMaterial({ color: 0x0a0b0e, specular: 0x2a3a4a, shininess: 22 }),
      shellDocked: new THREE.MeshPhongMaterial({ color: 0x111620, specular: 0x3c5566, shininess: 30 }),
      prism: new THREE.MeshPhongMaterial({ color: 0x0b0d11, specular: 0x33475a, shininess: 26, flatShading: true }),
      prismDocked: new THREE.MeshPhongMaterial({ color: 0x131a24, specular: 0x4a6a80, shininess: 34, flatShading: true }),
      collar: new THREE.MeshPhongMaterial({ color: 0x14181f, specular: 0x556677, shininess: 40 }),
      seamFree: new THREE.MeshBasicMaterial({ color: 0x0e2730 }),
      seamDocked: new THREE.MeshBasicMaterial({ color: 0x4fd8f0 }),
      slot: new THREE.MeshBasicMaterial({ color: 0x33465c, wireframe: true, transparent: true, opacity: 0.14 }),
      shadow: new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.4, depthWrite: false }),
    };
  }

  // The ball is the module's joint.  Each tapered octagonal arm is a separate part
  // hung on that joint: it swivels about the ball in two axes and can slide out
  // along its own axis, but never detaches — there are two nested groups per arm,
  // `joint` (rotation, pivot at the ball centre) and `arm` (the axial slide).
  function buildBot() {
    const group = new THREE.Group();
    const ball = new THREE.Mesh(geos.ball, mats.shell);
    group.add(ball);
    const shadow = new THREE.Mesh(geos.shadow, mats.shadow);
    shadow.rotation.x = -Math.PI / 2;
    group.add(shadow);

    const arms = [];
    for (const side of [-1, 1]) {
      const joint = new THREE.Group();      // ball joint, at the centre of the ball
      group.add(joint);
      const arm = new THREE.Group();        // the shard, free to slide along +-X
      joint.add(arm);

      // +Y of the cylinder is its narrow end, so rotating it onto +-X points the
      // taper outwards on both sides of the ball
      const prism = new THREE.Mesh(geos.prism, mats.prism);
      prism.rotation.z = -side * Math.PI / 2;
      prism.position.x = side * (geos.P0 + geos.P_LEN / 2);
      arm.add(prism);

      const tip = new THREE.Mesh(geos.cap, mats.prism);
      tip.position.x = side * geos.P1;
      tip.scale.x = 0.55;
      arm.add(tip);

      const collar = new THREE.Mesh(geos.collar, mats.collar);
      collar.rotation.z = -side * Math.PI / 2;
      collar.position.x = side * geos.P0;
      arm.add(collar);

      const seam = new THREE.Mesh(geos.seam, mats.seamFree);
      seam.position.x = side * geos.P0;
      arm.add(seam);

      arms.push({ joint, arm, side, prism, tip, seam });
    }
    return { group, ball, arms, shadow };
  }

  // ---- state ---------------------------------------------------------------
  let data = null;
  let size = 0.03;
  let height = 0.0126;   // the shard is a flat plate: it rests this high, not size/2
  let fps = 120;
  let modules = [];
  let ghosts = [];
  let armState = [];      // per-module {ext} smoothed so the arms do not twitch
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

  function setFrame(i) {
    if (!data) return;
    const last = data.frames.length - 1;
    const k = Math.max(0, Math.min(last, i));
    index = k;
    const f = data.frames[k];
    const latched = new Set();
    for (const [a, b] of f.w) { latched.add(a); latched.add(b); }
    for (let m = 0; m < modules.length; m++) {
      const p = f.m[m];
      const z0 = f.z ? f.z[m] : 0;
      modules[m].group.position.set(p[0], z0 + height / 2, -p[1]);
      modules[m].group.rotation.y = p[2];
      // the shadow stays on the floor and fades with altitude: that is the cue that
      // says "this bot is on the ground" rather than hanging in space
      const sh = modules[m].shadow;
      sh.position.set(0, -z0 - height / 2 + 0.0006, 0);
      const lift = Math.max(0, z0);
      sh.scale.setScalar(1 + lift * 14);
      sh.material.opacity = Math.max(0.05, 0.42 - lift * 3.2);
      const on = latched.has(m);
      const bot = modules[m];
      bot.ball.material = on ? mats.shellDocked : mats.shell;
      for (const arm of bot.arms) {
        arm.prism.material = on ? mats.prismDocked : mats.prism;
        arm.tip.material = on ? mats.prismDocked : mats.prism;
        arm.seam.material = on ? mats.seamDocked : mats.seamFree;
      }

      // articulation: the arms ride the ball.  Moving shards swing their arms out
      // and lift them apart; a latched shard pulls them in tight and locks.
      const prev = data.frames[Math.max(0, k - 1)];
      const vx = (p[0] - prev.m[m][0]) * fps;
      const vy = (p[1] - prev.m[m][1]) * fps;
      const vz = (z0 - (prev.z ? prev.z[m] : 0)) * fps;
      const motion = Math.hypot(vx, vy) + Math.abs(vz);
      // a latched arm is locked down; a free one sits open, so you can see the ball
      // is a joint and the tapers are parts that ride it
      const want = on ? 0.06 : Math.min(1, 0.62 + motion * 4);
      const state = armState[m];
      state.ext += (want - state.ext) * 0.22;

      const maxExt = size * 0.10;               // 3 mm of slide on a 30 mm module
      const swing = state.ext * 0.46;           // ~26 degrees at full extension
      const phase = k * 0.09 + m * 1.7;
      for (const a of bot.arms) {
        a.arm.position.x = a.side * state.ext * maxExt;
        a.joint.rotation.z = a.side * swing * Math.sin(phase + (a.side > 0 ? 0 : Math.PI));
        a.joint.rotation.y = -a.side * swing * 0.55 * Math.cos(phase * 0.8);
      }
    }
    dirty = true;
    if (api.onFrame) api.onFrame(k, f, data);
  }

  function clearScene() {
    for (const bot of modules) scene.remove(bot.group);
    for (const g of ghosts) scene.remove(g);
    modules = [];
    ghosts = [];
  }

  function setScene(next) {
    clearScene();
    data = next;
    size = data.module_size || 0.03;
    height = data.module_height || size * 0.42;
    fps = data.fps || 120;
    if (!geos) buildGeometry(size);

    for (const target of data.targets) {
      const g = new THREE.Mesh(geos.slot, mats.slot);
      g.position.set(target[0], (target[2] || 0) + height / 2, -target[1]);
      g.rotation.y = target[3] || 0;
      scene.add(g);
      ghosts.push(g);
    }
    const n = data.frames[0].m.length;
    for (let i = 0; i < n; i++) {
      const bot = buildBot();
      scene.add(bot.group);
      modules.push(bot);
    }
    armState = Array.from({ length: n }, () => ({ ext: 0 }));

    // frame the action, not the whole 1.2 m grid
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const f of data.frames) {
      for (const p of f.m) {
        x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]);
        y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
      }
    }
    const span = Math.max(x1 - x0, y1 - y0, 0.05);
    lookAt.set((x0 + x1) / 2, size * 0.6, -(y0 + y1) / 2);
    radius = Math.min(0.55, Math.max(0.12, span * 1.55));
    t = 0;
    setFrame(0);
    fit();
  }

  // ---- camera --------------------------------------------------------------
  let az = 0.72;
  let el = 0.52;
  let radius = 0.2;
  const lookAt = new THREE.Vector3(0, 0.018, 0);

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
    radius = Math.min(1.0, Math.max(0.06, radius * (1 + Math.sign(e.deltaY) * 0.08)));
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
