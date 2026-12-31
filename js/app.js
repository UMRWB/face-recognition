'use strict';
const $ = (id) => document.getElementById(id);
const engine = new FaceEngine();
let onGpu = false;

/* ---------- engine start-up ---------- */
const ready = engine.start(/[#&](cpu|gpu)\b/.exec(location.hash)?.[1], (p) => { $('engine-progress').value = p; })
  .then((target) => {
    onGpu = target === 'gpu';
    $('engine-progress').hidden = true;
    $('engine-text').textContent = `Ready, offline, using the ${onGpu ? 'graphics card' : 'processor'}`;
    document.body.dataset.engine = target;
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

function showResult(el, { kind, title, detail, score }) {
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
  meter.append(row, scale, make('p', 'detail', FaceDecision.rarity(score)));
  el.className = `result ${kind}`;
  el.dataset.score = score.toFixed(4);
  el.replaceChildren(words, meter);
}

/* ---------- photo slots ---------- */
const PHOTO_LIMIT = 1920;

class PhotoSlot {
  constructor(el, onChange) {
    this.name = el.dataset.slot;
    this.onChange = onChange;
    this.version = 0;
    this.template = null;
    this.problems = [];
    el.append($('slot-template').content.cloneNode(true));
    const q = (s) => el.querySelector(s);
    this.canvas = q('canvas'); this.facesEl = q('.faces'); this.note = q('.note');
    this.empty = q('label.empty'); this.clearButton = q('[data-act=clear]');
    q('h2').textContent = el.dataset.title;
    const input = q('input'), stage = q('.stage');
    input.setAttribute('aria-label', `Choose ${el.dataset.title.toLowerCase()}`);
    input.onchange = () => { if (input.files[0]) this.load(input.files[0]); input.value = ''; };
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
    this.template = null; this.faces = null; this.problems = []; this.busy = false;
    this.canvas.hidden = true; this.canvas.width = this.canvas.height = 1;
    this.facesEl.replaceChildren();
    this.empty.hidden = false; this.clearButton.hidden = true;
    this.say('');
    this.onChange();
  }

  async load(file) {
    this.clear();
    const version = this.version;
    const current = () => version === this.version;
    this.busy = true;
    this.onChange();
    try {
      let bitmap;
      try { bitmap = await createImageBitmap(file); } catch {
        throw new Error('This file could not be opened as an image. Try a JPG, PNG or WebP.');
      }
      if (!current()) return;
      const k = Math.min(1, PHOTO_LIMIT / Math.max(bitmap.width, bitmap.height));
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
      const found = await engine.photo(this.name, ctx.getImageData(0, 0, this.canvas.width, this.canvas.height));
      if (!current()) return;
      if (found.main < 0) throw new Error('No face found. Use a photo where the face is clearly visible.');
      this.faces = found.faces;
      this.drawFaces();
      await this.select(found.main);
    } catch (e) {
      if (!current()) return;
      this.busy = false;
      this.say(e.message, true);
      this.onChange();
    }
  }

  drawFaces() {
    this.facesEl.replaceChildren(...this.faces.map((f, i) => {
      const b = document.createElement('button');
      b.className = 'face';
      b.setAttribute('aria-label', `Use face ${i + 1} of ${this.faces.length}`);
      b.onclick = () => { if (i !== this.selected) this.select(i); };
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

  async select(index) {
    const version = this.version;
    this.selected = index;
    this.template = null;
    this.busy = true;
    [...this.facesEl.children].forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    this.say('Reading the face…');
    this.onChange();
    const current = () => version === this.version && index === this.selected;
    try {
      const template = await engine.template(this.name, index);
      if (!current()) return;
      this.template = template;
      this.problems = FaceDecision.problems(this.faces[index].quality);
      const many = this.faces.length > 1 ? `${this.faces.length} faces found. Click another to use it instead. ` : '';
      this.say(many + (this.problems.length ? `This face is ${this.problems.join(' and ')}, so the score is less reliable.` : many ? '' : 'Face found, good quality.'));
    } catch (e) {
      if (!current()) return;
      this.say(e.message, true);
    }
    this.busy = false;
    this.onChange();
  }
}

/* ---------- two photos ---------- */
const slots = {};
function showPhotos() {
  const { a, b } = slots, el = $('result-photos');
  if (!a || !b) return;
  delete el.dataset.score;
  if (a.busy || b.busy) return showWaiting(el, 'Working…');
  if (!a.template || !b.template) return showWaiting(el, 'Add two photos to compare the faces in them.');
  const score = cosine(a.template, b.template);
  showResult(el, { score, ...FaceDecision.judge(score, threshold(), a.problems.length + b.problems.length > 0) });
}
function cosine(x, y) { let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * y[i]; return s; }

/* ---------- camera ---------- */
const camera = {
  WINDOW: 8, NEEDED: 4, // frames pooled, frames required before giving a verdict
  stream: null,
  session: 0,
  track: null,
  message: '',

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
    let mirror = false;
    while (session === this.session) {
      if (video.readyState < 2 || document.hidden) { await new Promise((r) => setTimeout(r, 100)); continue; }
      const k = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
      canvas.width = Math.round(video.videoWidth * k); canvas.height = Math.round(video.videoHeight * k);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const size = { width: canvas.width, height: canvas.height };
      let seen;
      try {
        seen = await engine.frame(ctx.getImageData(0, 0, size.width, size.height), mirror);
      } catch (e) {
        if (session !== this.session) return;
        this.stop();
        $('cam-message').textContent = `The check stopped: ${e.message}`;
        return;
      }
      if (session !== this.session) return;
      mirror = !mirror; // alternate, so pooling frames also pools the mirrored view
      this.update(seen, size);
      await new Promise(requestAnimationFrame);
    }
  },

  /** Add a frame to the current person's evidence, or start over if the person changed. */
  update(seen, size) {
    this.draw(seen, size);
    if (!seen.count) {
      if (this.track && ++this.track.missed > 1) this.track = null;
      this.say('No face in view. Face the camera.');
      return this.show();
    }
    const t = this.track;
    if (!t || overlap(t.box, seen.box) < 0.15 || (t.frames.length && cosine(poolFrames(t.frames), seen.embedding) < 0.3)) {
      this.track = { frames: [], live: [], box: seen.box, missed: 0 };
    }
    this.track.box = seen.box;
    this.track.missed = 0;
    if (seen.live !== null) keep(this.track.live, seen.live, this.WINDOW);
    this.track.edge = seen.live === null;
    const problems = FaceDecision.problems(seen.quality);
    const others = seen.count > 1 ? 'Several faces in view, using the most prominent one. ' : '';
    if (problems.length) {
      this.say(`${others}Waiting for a better view: the face is ${problems.join(' and ')}.`);
    } else {
      keep(this.track.frames, seen.embedding, this.WINDOW);
      this.say(others || 'Face in view.');
    }
    this.show();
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

  show() {
    const el = $('result-camera'), ref = slots.ref, t = this.track;
    delete el.dataset.score;
    if (ref?.busy) return showWaiting(el, 'Working…');
    if (!ref?.template) return showWaiting(el, 'Add a reference photo, then start the camera.');
    if (!this.stream) return showWaiting(el, 'Start the camera to compare it with the reference photo.');
    if (!t) return showWaiting(el, 'Waiting for a face in the camera.');
    if (t.frames.length < this.NEEDED) return showWaiting(el, `Hold still, checking… ${t.frames.length} of ${this.NEEDED}`);
    const score = cosine(poolFrames(t.frames), ref.template);
    let verdict = FaceDecision.judge(score, threshold(), ref.problems.length > 0);
    if ($('live-check').checked && verdict.kind === 'yes') {
      if (t.edge || t.live.length < this.NEEDED) {
        verdict = { kind: 'unsure', title: 'Move back a little', detail: 'The face matches, but it is too close to the edge of the picture to check that it is a live person.' };
      } else if (median(t.live) < FaceDecision.liveThreshold) {
        verdict = { kind: 'unsure', title: 'May not be a live person', detail: 'The face matches, but it looks like a photo or a screen. If you are really there, face the camera in even light, away from bright windows.' };
      } else {
        verdict.detail += ' Looks like a live person.';
      }
    }
    showResult(el, { score, ...verdict });
  },
};

function keep(list, item, max) { list.push(item); if (list.length > max) list.shift(); }
function median(list) { const s = [...list].sort((a, b) => a - b); return s[s.length >> 1]; }
const { iou: overlap, pool: poolFrames } = FaceCoreFactory();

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
  (open.find((s) => !s.faces && !s.busy) || open[open.length - 1]).load(file);
});
