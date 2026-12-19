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
  // The printed reference model (MakerWorld 64069) and the film still agree on
  // the parts: a plain ball in the middle, and on each side a rounded bulb
  // seated in the ball, carrying an octagonal taper that ends in a rounded nose.
  // Built inside the 30 mm x 12.6 mm collision cell, so two bots can never clip.
  let geos = null;
  let mats = null;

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
  // Sits 5% proud of the ball, like the glued-in face insert on the printed head;
  // the offset also keeps it well clear of the ball in the depth buffer.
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

  function buildGeometry(size) {
    const BALL_R = size * 0.21;        // ball Ø 12.6 mm, the module thickness
    const BULB_R = size * 0.150;       // rounded arm base, Ø 9 mm
    const BULB_X = size * 0.215;       // bulb seat: sunk into the ball socket
    const ROOT_X = size * 0.270;       // octagonal taper starts here
    const TIP_X = size * 0.455;        // ...and ends in the rounded nose
    const R0 = size * 0.160;           // taper half-width at the base (corner)
    const R1 = size * 0.062;           // taper half-width at the tip (corner)
    const P_LEN = TIP_X - ROOT_X;
    const SEAM_X = ROOT_X - size * 0.028;

    // thin ring on the bulb just behind the taper: the latch seam
    const seam = new THREE.TorusGeometry(size * 0.149, size * 0.0038, 6, 44);
    seam.rotateY(Math.PI / 2);

    geos = {
      ball: new THREE.SphereGeometry(BALL_R, 28, 18),
      bulb: new THREE.SphereGeometry(BULB_R, 20, 14),
      prism: new THREE.CylinderGeometry(R1, R0, P_LEN, 8, 1, false, Math.PI / 8),
      nose: new THREE.SphereGeometry(R1, 12, 8),
      seam,
      face: faceGeometry(BALL_R, BALL_R * 0.68),
      slot: new THREE.SphereGeometry(BALL_R * 0.94, 10, 8),
      // soft contact shadow so a resting bot reads as planted, not hovering
      shadow: new THREE.CircleGeometry(BALL_R * 1.45, 18),
      BALL_R, BULB_X, ROOT_X, TIP_X, P_LEN, SEAM_X,
    };

    // matte black, the way the bots read on screen
    mats = {
      // Phong, not PBR: with no GPU the standard material's per-pixel BRDF is the
      // single most expensive thing in the scene, and matte black bots do not need it
      shell: new THREE.MeshPhongMaterial({ color: 0x0a0b0e, specular: 0x2a3a4a, shininess: 22 }),
      shellDocked: new THREE.MeshPhongMaterial({ color: 0x111620, specular: 0x3c5566, shininess: 30 }),
      arm: new THREE.MeshPhongMaterial({ color: 0x0b0d11, specular: 0x33475a, shininess: 26 }),
      armDocked: new THREE.MeshPhongMaterial({ color: 0x131a24, specular: 0x4a6a80, shininess: 34 }),
      prism: new THREE.MeshPhongMaterial({ color: 0x0b0d11, specular: 0x33475a, shininess: 26, flatShading: true }),
      prismDocked: new THREE.MeshPhongMaterial({ color: 0x131a24, specular: 0x4a6a80, shininess: 34, flatShading: true }),
      seamFree: new THREE.MeshBasicMaterial({ color: 0x0e2730 }),
      seamDocked: new THREE.MeshBasicMaterial({ color: 0x4fd8f0 }),
      faceHappy: new THREE.MeshBasicMaterial({ map: faceTexture('happy'), toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
      faceAngry: new THREE.MeshBasicMaterial({ map: faceTexture('angry'), toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
      slot: new THREE.MeshBasicMaterial({ color: 0x33465c, wireframe: true, transparent: true, opacity: 0.14 }),
      shadow: new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.4, depthWrite: false }),
    };
  }

  // The ball is the module's joint.  Each arm (bulb + octagonal taper + nose) is
  // a separate part hung on that joint: it swivels about the ball in two axes
  // and can slide out along its own axis, but never detaches — there are two
  // nested groups per arm, `joint` (rotation, pivot at the ball centre) and
  // `arm` (the axial slide).
  function buildBot() {
    const group = new THREE.Group();
    const ball = new THREE.Mesh(geos.ball, mats.shell);
    group.add(ball);
    const shadow = new THREE.Mesh(geos.shadow, mats.shadow);
    shadow.rotation.x = -Math.PI / 2;
    group.add(shadow);
    const face = new THREE.Mesh(geos.face, mats.faceHappy);
    face.visible = false;
    group.add(face);

    const arms = [];
    for (const side of [-1, 1]) {
      const joint = new THREE.Group();      // ball joint, at the centre of the ball
      group.add(joint);
      const arm = new THREE.Group();        // the part, free to slide along +-X
      joint.add(arm);

      // rounded bulb seated against the ball, then the octagonal taper
      const bulb = new THREE.Mesh(geos.bulb, mats.arm);
      bulb.position.x = side * geos.BULB_X;
      arm.add(bulb);

      // +Y of the cylinder is its narrow end, so rotating it onto +-X points the
      // taper outwards on both sides of the ball
      const prism = new THREE.Mesh(geos.prism, mats.prism);
      prism.rotation.z = -side * Math.PI / 2;
      prism.position.x = side * (geos.ROOT_X + geos.P_LEN / 2);
      arm.add(prism);

      const nose = new THREE.Mesh(geos.nose, mats.arm);
      nose.position.x = side * geos.TIP_X;
      nose.scale.x = 0.62;
      arm.add(nose);

      const seam = new THREE.Mesh(geos.seam, mats.seamFree);
      seam.position.x = side * geos.SEAM_X;
      arm.add(seam);

      arms.push({ joint, arm, side, bulb, prism, nose, seam });
    }
    return { group, ball, arms, shadow, face };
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

    // each docked group gets one face on its lead bot: the end of the chain with
    // the highest index.  The first group wears the yellow happy face, a second
    // group the red angry one; single bots stay plain black.
    const adj = new Map();
    for (const [a, b] of f.w) {
      if (!adj.has(a)) adj.set(a, []);
      if (!adj.has(b)) adj.set(b, []);
      adj.get(a).push(b);
      adj.get(b).push(a);
    }
    const faces = new Map();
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
      faces.set(Math.max(...(ends.length ? ends : comp)), groupNo % 2);
      groupNo++;
    }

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
        arm.bulb.material = on ? mats.armDocked : mats.arm;
        arm.nose.material = on ? mats.armDocked : mats.arm;
        arm.prism.material = on ? mats.prismDocked : mats.prism;
        arm.seam.material = on ? mats.seamDocked : mats.seamFree;
      }
      const faceKind = faces.get(m);
      bot.face.visible = faceKind !== undefined;
      if (faceKind !== undefined) bot.face.material = faceKind === 0 ? mats.faceHappy : mats.faceAngry;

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
