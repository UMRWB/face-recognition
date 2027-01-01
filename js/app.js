'use strict';
const $ = (id) => document.getElementById(id);
const engine = new FaceEngine();
const { cosine, iou: overlap, pool } = engine.core;

/* ---------- engine start-up ---------- */
const ready = engine.start((p) => { $('engine-progress').value = p; }).then(() => {
  $('engine-progress').hidden = true;
  $('engine-text').textContent = 'Ready, works offline';
  document.body.dataset.engine = 'ready';
});
ready.catch((e) => {
  $('engine').classList.add('failed');
  $('engine-progress').hidden = true;
  $('engine-text').textContent = `Could not start: ${e.message}`;
});

/* ---------- strictness ---------- */
for (const [key, level] of Object.entries(FaceDecision.levels)) $('strictness').add(new Option(level.label, key));
$('strictness').value = FaceDecision.defaultLevel;
$('strictness').onchange = () => { showPhotos(); camera.show(); };
const threshold = () => FaceDecision.levels[$('strictness').value].threshold;

/* ---------- result card ---------- */
function showWaiting(el, text) {
  el.className = 'result waiting';
  el.replaceChildren(Object.assign(document.createElement('p'), { textContent: text }));
}

function showResult(el, { kind, title, detail, score, comparisons }) {
  const make = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls, textContent: text || '' });
  const shown = (v) => Math.round(Math.max(0, Math.min(1, v)) * 100);
  const words = make('div', '');
  words.append(make('p', 'verdict', title), make('p', 'detail', detail));
  const meter = make('div', '');
  const row = make('p', 'score', 'Similarity');
  row.append(make('strong', '', `${shown(score)} / 100`));
  const scale = make('div', 'scale');
  const fill = make('div', 'fill');
  fill.style.width = `${shown(score)}%`;
  const mark = make('div', 'mark');
  mark.style.left = `${shown(threshold())}%`;
  mark.append(make('span', '', `match from ${shown(threshold())}`));
  scale.append(fill, mark);
  meter.append(row, scale, make('p', 'detail', FaceDecision.rarity(score, comparisons)));
  el.className = `result ${kind}`;
  el.dataset.score = score.toFixed(4);
  el.replaceChildren(words, meter);
}

/* ---------- photo slots ---------- */
const PHOTO_LIMIT = 12e6; // pixels; enough for the small faces in a large group photo

class PhotoSlot {
  constructor(el, onChange) {
    this.name = el.dataset.slot;
    this.onChange = onChange;
    this.version = 0;
    this.faces = null;
    this.picked = null; // index of a face the user clicked; null = choose automatically
    this.opening = false;
    el.append($('slot-template').content.cloneNode(true));
    const q = (s) => el.querySelector(s);
    this.canvas = q('canvas'); this.facesEl = q('.faces'); this.note = q('.note');
    this.empty = q('label.empty'); this.clearButton = q('[data-act=clear]'); this.autoButton = q('[data-act=auto]');
    q('h2').textContent = el.dataset.title;
    const input = q('input'), stage = q('.stage');
    input.setAttribute('aria-label', `Choose ${el.dataset.title.toLowerCase()}`);
    input.onchange = () => { if (input.files[0]) this.load(input.files[0]); input.value = ''; };
    this.autoButton.onclick = () => this.pick(null);
    this.clearButton.onclick = () => { this.clear(); input.focus(); };
    stage.ondragover = (e) => { e.preventDefault(); stage.classList.add('over'); };
    stage.ondragleave = () => stage.classList.remove('over');
    stage.ondrop = (e) => {
      e.preventDefault();
      stage.classList.remove('over');
      const file = [...e.dataTransfer.files].find((f) => f.type.startsWith('image/')) || e.dataTransfer.files[0];
      if (file) this.load(file);
    };
    new ResizeObserver(() => this.placeFaces()).observe(stage);
  }

  say(text, bad) { this.note.textContent = text; this.note.classList.toggle('bad', !!bad); }

  clear() {
    this.version++;
    engine.forget(this.image, this.faces);
    this.image = null;
    this.faces = null; this.picked = null; this.opening = false;
    this.canvas.hidden = true; this.canvas.width = this.canvas.height = 1;
    this.facesEl.replaceChildren();
    this.empty.hidden = false; this.clearButton.hidden = this.autoButton.hidden = true;
    this.say('');
    this.onChange();
  }

  async load(file) {
    this.clear();
    const version = this.version;
    const current = () => version === this.version;
    this.opening = true;
    this.onChange();
    try {
      let bitmap;
      try { bitmap = await createImageBitmap(file); } catch {
        throw new Error('This file could not be opened as an image. Try a JPG, PNG or WebP.');
      }
      if (!current()) return;
      const k = Math.min(1, Math.sqrt(PHOTO_LIMIT / (bitmap.width * bitmap.height)), 16000 / Math.max(bitmap.width, bitmap.height));
      this.canvas.width = Math.max(1, Math.round(bitmap.width * k));
      this.canvas.height = Math.max(1, Math.round(bitmap.height * k));
      const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
      ctx.imageSmoothingQuality = 'high';
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
      ctx.drawImage(bitmap, 0, 0, this.canvas.width, this.canvas.height);
      bitmap.close();
      this.canvas.hidden = false; this.empty.hidden = true; this.clearButton.hidden = false;
      this.say('Looking for a face…');
      await ready;
      if (!current()) return;
      this.image = ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
      const found = await engine.photo(this.image);
      if (!current()) return;
      this.image = null;
      if (found.main < 0) throw new Error('No face found. Use a photo where the face is clearly visible.');
      this.faces = found.faces;
      this.main = found.main;
      this.opening = false;
      this.drawFaces();
      this.prepare();
      this.pick(null);
    } catch (e) {
      if (!current()) return;
      this.opening = false;
      this.faces = null;
      this.facesEl.replaceChildren();
      this.say(e.message, true);
      this.onChange();
    }
  }

  drawFaces() {
    this.facesEl.replaceChildren(...this.faces.map((f, i) => {
      const b = document.createElement('button');
      b.className = 'face';
      b.setAttribute('aria-label', `Use face ${i + 1} of ${this.faces.length}`);
      b.onclick = () => this.pick(i);
      return b;
    }));
    this.placeFaces();
  }

  placeFaces() {
    if (!this.faces) return;
    const { clientWidth: W, clientHeight: H } = this.facesEl.parentElement;
    const { width: w, height: h } = this.canvas;
    const k = Math.min(W / w, H / h), ox = (W - w * k) / 2, oy = (H - h * k) / 2;
    [...this.facesEl.children].forEach((b, i) => {
      const [x1, y1, x2, y2] = this.faces[i].box;
      Object.assign(b.style, {
        left: `${ox + x1 * k}px`, top: `${oy + y1 * k}px`, width: `${(x2 - x1) * k}px`, height: `${(y2 - y1) * k}px`,
      });
    });
  }

  /** Faces that may be compared: the one the user clicked, or all of them. */
  get candidates() { return this.picked === null ? this.faces : [this.faces[this.picked]]; }
  get problems() { return FaceDecision.problems(this.faces[this.selected].quality); }

  /** Fix the face by hand, or hand the choice back with null. */
  pick(index) {
    this.picked = index;
    this.highlight(index ?? this.main);
    this.onChange();
  }

  highlight(index) {
    this.selected = index;
    [...this.facesEl.children].forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    this.autoButton.hidden = this.picked === null;
    this.describe();
  }

  /** Start on the slow part before the other photo arrives. Errors resurface in the comparison. */
  prepare() {
    if (this.faces.length === 1) engine.template(this.faces[0]).catch(() => {});
    else for (const f of this.faces) engine.sketch(f).catch(() => {});
  }

  describe(matched) {
    const n = this.faces.length;
    const poor = this.problems.length ? `This face is ${this.problems.join(' and ')}, so the score is less reliable.` : '';
    if (n === 1) return this.say(poor || 'Face found, good quality.');
    const how = this.picked !== null ? 'Using the one you chose.'
      : matched ? 'Using the most similar one. Click another to use it instead.'
        : 'The most similar one will be picked for you, or click one.';
    this.say(`${n} faces found. ${how} ${poor}`.trim());
  }
}

/* ---------- two photos ---------- */
const slots = {};
let photoRun = 0;
async function showPhotos() {
  const { a, b } = slots, el = $('result-photos'), run = ++photoRun;
  if (!a || !b) return;
  delete el.dataset.score;
  if (a.opening || b.opening) return showWaiting(el, 'Working…');
  if (!a.faces || !b.faces) {
    for (const s of [a, b]) if (s.faces) s.highlight(s.picked ?? s.main);
    return showWaiting(el, 'Add two photos to compare the faces in them.');
  }
  const counts = [a.candidates.length, b.candidates.length];
  showWaiting(el, Math.max(...counts) > 1 ? `Comparing ${Math.max(...counts)} faces…` : 'Comparing…');
  let best;
  try { best = await engine.closest(a.candidates, b.candidates); } catch (e) {
    if (run === photoRun) showWaiting(el, `The comparison stopped: ${e.message}`);
    return;
  }
  if (run !== photoRun) return;
  use(a, best.i);
  use(b, best.j);
  showResult(el, { score: best.score, comparisons: best.comparisons, ...verdictFor(best, counts, [a.faces[a.selected], b.faces[b.selected]]) });
}
function verdictFor({ score, unreadable }, counts, faces) {
  const doubtful = faces.some((f) => FaceDecision.problems(f.quality).length);
  return FaceDecision.judge(score, threshold(), {
    counts, unreadable,
    poor: faces.map((f) => f.quality.poor),
    caution: doubtful ? ' Photo quality is limited, so try a clearer one to be sure.' : '',
  });
}

/** Show which of a slot's candidate faces was used. */
function use(slot, candidate) {
  slot.highlight(slot.picked ?? candidate);
  slot.describe(true);
}

/* ---------- camera ---------- */
const camera = {
  WINDOW: 8, NEEDED: 4, // views of the face pooled, views required before giving a verdict
  LIVE_WINDOW: 15, // frames whose liveness scores are combined
  FRAME_MS: 66, // look for the face about 15 times a second
  RECHECK_MS: 1000, // once enough views are pooled, recognise again only this often
  stream: null,
  session: 0,
  track: null,
  run: 0,

  async start(deviceId) {
    this.stop();
    const session = this.session;
    $('cam-start').disabled = true;
    try {
      if (!navigator.mediaDevices) throw new Error('This browser does not allow camera access for local files. Open this page in Chrome or Edge.');
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'user' }) },
      });
      if (session !== this.session) { stream.getTracks().forEach((t) => t.stop()); return; }
      this.stream = stream;
      const track = stream.getVideoTracks()[0];
      track.onended = () => { if (this.stream === stream) { this.stop(); $('cam-message').textContent = 'The camera was disconnected.'; } };
      const video = $('video');
      video.srcObject = stream;
      const selfie = track.getSettings().facingMode !== 'environment';
      video.classList.toggle('selfie', selfie); $('cam-overlay').classList.toggle('selfie', selfie);
      await video.play();
      if (session !== this.session) return;
      video.hidden = $('cam-overlay').hidden = $('cam-stop').hidden = false;
      $('cam-empty').hidden = true;
      engine.cameraOn = true;
      this.listDevices(track.getSettings().deviceId);
      this.show();
      this.loop(session);
    } catch (e) {
      if (session !== this.session) return;
      this.stop();
      $('cam-message').textContent = {
        NotAllowedError: 'Camera access was blocked. Allow it in the browser’s address bar, then try again.',
        NotFoundError: 'No camera was found on this device.',
        NotReadableError: 'The camera is being used by another app. Close it, then try again.',
      }[e.name] || e.message;
    } finally {
      $('cam-start').disabled = false;
    }
  },

  stop() {
    this.session++;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.track = null;
    engine.cameraOn = false;
    engine.next();
    $('video').srcObject = null;
    $('video').hidden = $('cam-overlay').hidden = $('cam-stop').hidden = $('cam-pick').hidden = true;
    $('cam-empty').hidden = false;
    $('cam-message').textContent = 'Video is checked on this device and never saved.';
    this.say('');
    this.show();
  },

  async listDevices(active) {
    const list = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    $('cam-device').replaceChildren(...list.map((d, i) => new Option(d.label || `Camera ${i + 1}`, d.deviceId)));
    $('cam-device').value = active;
    $('cam-pick').hidden = list.length < 2 || !this.stream;
  },

  say(text) { $('cam-note').textContent = text; },

  async loop(session) {
    const video = $('video');
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    try { await ready; } catch { this.say('The recognition engine did not start.'); return; }
    while (session === this.session) {
      const began = performance.now();
      if (video.readyState < 2 || document.hidden) { await new Promise((r) => setTimeout(r, 100)); continue; }
      const k = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
      const size = { width: Math.round(video.videoWidth * k), height: Math.round(video.videoHeight * k) };
      if (canvas.width !== size.width || canvas.height !== size.height) Object.assign(canvas, size);
      ctx.drawImage(video, 0, 0, size.width, size.height);
      try {
        const seen = await engine.look(ctx.getImageData(0, 0, size.width, size.height));
        if (session !== this.session) return;
        this.update(seen, size);
      } catch (e) {
        return this.fail(session, e);
      }
      await new Promise((r) => setTimeout(r, Math.max(0, this.FRAME_MS - (performance.now() - began))));
    }
  },

  fail(session, e) {
    if (session !== this.session) return;
    this.stop();
    $('cam-message').textContent = `The check stopped: ${e.message}`;
  },

  newTrack(box) { return { views: [], live: [], box, missed: 0, mirror: false, checked: 0, pending: 0 }; },

  /** Follow the face from frame to frame, or start over if it is somewhere else. */
  update(seen, size) {
    this.draw(seen, size);
    if (!seen.count) {
      if (this.track && ++this.track.missed > 2) { this.track = null; this.show(); }
      this.say('No face in view. Face the camera.');
      return;
    }
    const fresh = !this.track || overlap(this.track.box, seen.box) < 0.15;
    if (fresh) this.track = this.newTrack(seen.box);
    const t = this.track;
    t.box = seen.box;
    t.missed = 0;
    t.edge = seen.live === null;
    if (!t.edge) keep(t.live, seen.live, this.LIVE_WINDOW);
    const problems = FaceDecision.problems(seen.quality);
    const others = seen.count > 1 ? 'Several faces in view, using the most prominent one. ' : '';
    this.say(problems.length ? `${others}Waiting for a better view: the face is ${problems.join(' and ')}.` : others || 'Face in view.');
    const missing = this.WINDOW - t.views.length - t.pending;
    const due = missing > 0 ? t.pending < Math.max(1, engine.workers.length - 1)
      : !t.pending && performance.now() - t.checked > this.RECHECK_MS;
    if (!problems.length && due) this.recognise(t, seen, this.session);
    if (fresh) this.show();
  },

  /** Add one more view of the tracked face to its template. */
  async recognise(t, seen, session) {
    t.pending++;
    try {
      // Alternate mirrored views, so pooling frames also pools the mirror image.
      const view = await engine.embed(seen.crop, t.mirror = !t.mirror);
      if (session !== this.session || t !== this.track) return;
      if (t.views.length && cosine(pool(t.views), view) < 0.3) {
        this.track = this.newTrack(t.box); // someone else took their place
        return this.show();
      }
      keep(t.views, view, this.WINDOW);
      t.checked = performance.now();
      t.face = { crop: seen.crop, quality: seen.quality, sketch: t.face?.sketch, template: Promise.resolve(pool(t.views)) };
      this.show();
    } catch (e) {
      this.fail(session, e);
    } finally {
      t.pending--;
    }
  },

  draw(seen, size) {
    const c = $('cam-overlay');
    c.width = size.width; c.height = size.height;
    if (!seen.count) return;
    const g = c.getContext('2d');
    const [x1, y1, x2, y2] = seen.box;
    for (const [colour, width] of [['rgba(0,0,0,.55)', 7], ['#fff', 3]]) {
      g.strokeStyle = colour; g.lineWidth = width * size.width / 900;
      g.beginPath(); g.roundRect(x1, y1, x2 - x1, y2 - y1, 10); g.stroke();
    }
  },

  async show() {
    const el = $('result-camera'), ref = slots.ref, t = this.track, run = ++this.run;
    const wait = (text) => { delete el.dataset.score; showWaiting(el, text); };
    if (ref?.opening) return wait('Working…');
    if (!ref?.faces) return wait('Add a reference photo, then start the camera.');
    if (!this.stream) {
      ref.highlight(ref.picked ?? ref.main);
      return wait('Start the camera to compare it with the reference photo.');
    }
    if (!t) return wait('Waiting for a face in the camera.');
    if (t.views.length < this.NEEDED) return wait(`Hold still, checking… ${t.views.length} of ${this.NEEDED}`);
    let best;
    try { best = await engine.closest(ref.candidates, [t.face]); } catch (e) { return this.fail(this.session, e); }
    if (run !== this.run) return;
    const { score, i, comparisons } = best;
    use(ref, i);
    let verdict = verdictFor(best, [1, comparisons], [t.face, ref.faces[ref.selected]]);
    if ($('live-check').checked && verdict.kind === 'yes') {
      if (t.edge || !t.live.length) {
        verdict = { kind: 'unsure', title: 'Move back a little', detail: 'The face matches, but it is too close to the edge of the picture to check that it is a live person.' };
      } else if (median(t.live) < FaceDecision.liveThreshold) {
        verdict = { kind: 'unsure', title: 'May not be a live person', detail: 'The face matches, but it looks like a photo or a screen. If you are really there, face the camera in even light, away from bright windows.' };
      } else {
        verdict.detail += ' Looks like a live person.';
      }
    }
    showResult(el, { score, comparisons, ...verdict });
  },
};

function keep(list, item, max) { list.push(item); if (list.length > max) list.shift(); }
function median(list) { const s = [...list].sort((a, b) => a - b); return s[s.length >> 1]; }

$('cam-start').onclick = () => camera.start();
$('cam-stop').onclick = () => { camera.stop(); $('cam-start').focus(); };
$('cam-device').onchange = (e) => camera.start(e.target.value);
$('live-check').onchange = () => camera.show();
addEventListener('pagehide', () => camera.stop());

/* ---------- set-up ---------- */
document.querySelectorAll('.slot').forEach((el) => {
  slots[el.dataset.slot] = new PhotoSlot(el, el.dataset.slot === 'ref' ? () => camera.show() : showPhotos);
});
showPhotos();
camera.show();

const tabs = [...document.querySelectorAll('[role=tab]')];
function openTab(tab) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute('aria-selected', on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute('aria-controls')).hidden = !on;
  }
  if (tab.id !== 'tab-camera') camera.stop();
}
tabs.forEach((t, i) => {
  t.onclick = () => openTab(t);
  t.onkeydown = (e) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const next = tabs[(i + 1) % tabs.length];
    openTab(next);
    next.focus();
  };
});

// A photo dropped beside a slot must not replace the page.
for (const type of ['dragover', 'drop']) addEventListener(type, (e) => e.preventDefault());
// Paste fills the first empty slot of the open tab.
addEventListener('paste', (e) => {
  const file = [...e.clipboardData.files].find((f) => f.type.startsWith('image/'));
  if (!file) return;
  const open = $('panel-camera').hidden ? [slots.a, slots.b] : [slots.ref];
  (open.find((s) => !s.faces && !s.opening) || open[open.length - 1]).load(file);
});
