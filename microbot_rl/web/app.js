/** The app: task buttons on the left, the swarm doing that task on the right. */
import { createStage } from './stage.js';

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

const cache = new Map();
let stage = null;
let tasks = [];
let current = null;
let speed = 0.5;          // rollouts are 120 Hz recordings; half speed reads better
const SPEEDS = [0.25, 0.5, 1];

async function loadScene(task) {
  if (cache.has(task.id)) return cache.get(task.id);
  const res = await fetch(task.scene, { cache: 'no-store' });
  if (!res.ok) throw new Error(`scene ${task.id}: HTTP ${res.status}`);
  const data = await res.json();
  cache.set(task.id, data);
  return data;
}

function fmtTime(sec) {
  return sec < 10 ? `${sec.toFixed(2)}s` : `${sec.toFixed(1)}s`;
}

async function select(task) {
  if (!stage) return;
  current = task;
  for (const btn of document.querySelectorAll('.task')) {
    btn.classList.toggle('active', btn.dataset.id === task.id);
  }
  $('#hud-task').textContent = task.label;
  $('#hud-note').textContent = task.note || '';
  $('#loading').hidden = false;
  try {
    const data = await loadScene(task);
    stage.setScene(data);
    const nmod = data.frames[0].m.length;
    $('#hud-scene').textContent = `${nmod} module${nmod === 1 ? '' : 's'} · ${fmtTime(data.frames.length / (data.fps || 120))} at 1×`;
    $('#hud-rms').textContent = `${data.rms_mm.toFixed(1)} mm`;
    $('#hud-formed').textContent = data.formed ? 'yes' : 'not yet';
    $('#hud-formed').className = data.formed ? 'ok' : 'warn';
    stage.setSpeed(speed);
    stage.setLoop($('#loop').classList.contains('on'));
    stage.play();
  } catch (err) {
    $('#hud-note').textContent = `could not load ${task.scene}: ${err.message}`;
  } finally {
    $('#loading').hidden = true;
  }
}

function buildRail() {
  const list = $('#tasks');
  list.textContent = '';
  tasks.forEach((task, i) => {
    const btn = el('button', 'task');
    btn.dataset.id = task.id;
    btn.append(el('span', 'task-label', task.label), el('span', 'task-sub', task.sub));
    btn.title = `${task.note} (press ${i + 1})`;
    btn.addEventListener('click', () => select(task));
    list.append(btn);
  });
}

function wireControls() {
  $('#play').addEventListener('click', () => stage.toggle());
  $('#restart').addEventListener('click', () => stage.restart());

  $('#speed').addEventListener('click', () => {
    const i = (SPEEDS.indexOf(speed) + 1) % SPEEDS.length;
    speed = SPEEDS[i];
    stage.setSpeed(speed);
    $('#speed').textContent = `${speed}×`;
  });

  $('#loop').addEventListener('click', () => {
    const on = $('#loop').classList.toggle('on');
    stage.setLoop(on);
    $('#loop').setAttribute('aria-pressed', String(on));
  });

  $('#scrub').addEventListener('input', (e) => {
    stage.pause();
    stage.seek(Number(e.target.value));
  });

  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, textarea')) return;
    if (e.code === 'Space') { e.preventDefault(); stage.toggle(); }
    else if (e.key === 'r' || e.key === 'R') stage.restart();
    else if (e.key >= '1' && e.key <= '9') {
      const task = tasks[Number(e.key) - 1];
      if (task) select(task);
    }
  });

  stage.onState = (playing) => {
    $('#play').textContent = playing ? 'Pause' : 'Play';
    $('#play').classList.toggle('on', playing);
  };

  stage.onFrame = (i, frame, data) => {
    const total = data.total_pairs ?? (data.pairs ? data.pairs.length : 0);
    $('#hud-docks').textContent = data.total_pairs === 0
      ? (frame.c ? 'yes' : 'no')
      : `${frame.w.length} / ${total}`;
    $('#hud-time').textContent = fmtTime(i / (data.fps || 120));
    const scrub = $('#scrub');
    scrub.max = String(data.frames.length - 1);
    if (document.activeElement !== scrub) scrub.value = String(i);
  };
}

async function boot() {
  stage = await createStage({ canvas: $('#stage'), wrap: $('#stage-wrap') });
  window.microbotStage = stage;    // console / test hook
  wireControls();
  const res = await fetch('tasks.json', { cache: 'no-store' });
  tasks = await res.json();
  buildRail();
  document.body.classList.add('ready');
  if (tasks.length) select(tasks[0]);
}

boot().catch((err) => {
  $('#hud-note').textContent = `app failed to start: ${err.message}`;
});
