/*
 * Development only. Ruins photos in many ways and checks what the app would say.
 *
 *   node tools/stress.js run <lfw dir> <pairs.txt> <models dir> <out prefix> <shard>/<shards> <first person> <people> [condition,...]
 *   node tools/stress.js report <out prefix> <shards>
 *   node tools/stress.js centres <out prefix> <shards> <centres.json>
 *
 * `run` takes two photos of each person, ruins both, and stores templates of the
 * clean and ruined versions. `report` applies js/decision.js to every pairing.
 * `centres` locates the spots where unreadable faces gather, for
 * tools/make-calibration.js; use people that `report` is not run on.
 *
 * Needs: npm i onnxruntime-node jpeg-js
 */
const fs = require('fs');
const path = require('path');
const { createRequire } = require('module');
const core = require('../js/core.js');
const Decision = new Function(`${fs.readFileSync(require.resolve('../js/decision.js'), 'utf8')}; return FaceDecision;`)();

/* ---------- ways to ruin a photo ---------- */
const pixels = (change) => (img) => {
  const data = new Uint8ClampedArray(img.data);
  for (let i = 0; i < data.length; i += 4) data.set(change(data[i], data[i + 1], data[i + 2]), i);
  return { ...img, data };
};
const gain = (k) => pixels((r, g, b) => [r * k, g * k, b * k]);
const turn = (degrees) => (img) => {
  const { width: w, height: h, data } = img, a = degrees * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const u = x - w / 2 + 0.5, v = y - h / 2 + 0.5;
      const X = Math.round(c * u + s * v + w / 2 - 0.5), Y = Math.round(-s * u + c * v + h / 2 - 0.5);
      if (X >= 0 && Y >= 0 && X < w && Y < h) out.set(data.subarray((Y * w + X) * 4, (Y * w + X) * 4 + 4), (y * w + x) * 4);
    }
  }
  return { ...img, data: out };
};
const shrink = (k) => (img) => core.resample(core.resample(img, img.width / k | 0, img.height / k | 0), img.width, img.height);
const blur = (radius) => (img) => {
  const { width: w, height: h } = img;
  let data = img.data;
  for (let pass = 0; pass < 6; pass++) {
    const step = pass % 2 ? w : 1, out = new Uint8ClampedArray(data.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const at = pass % 2 ? y : x, end = pass % 2 ? h : w, sum = [0, 0, 0];
        let n = 0;
        for (let k = Math.max(-radius, -at); k <= radius && at + k < end; k++, n++) {
          const p = (y * w + x + k * step) * 4;
          sum[0] += data[p]; sum[1] += data[p + 1]; sum[2] += data[p + 2];
        }
        out.set([sum[0] / n, sum[1] / n, sum[2] / n, 255], (y * w + x) * 4);
      }
    }
    data = out;
  }
  return { ...img, data };
};
const cover = (x0, y0, x1, y1, colour) => (img) => {
  const data = new Uint8ClampedArray(img.data);
  for (let y = y0 * img.height | 0; y < y1 * img.height; y++) {
    for (let x = x0 * img.width | 0; x < x1 * img.width; x++) data.set(colour, (y * img.width + x) * 4);
  }
  return { ...img, data };
};
const noise = (amount) => (img) => {
  let seed = 5;
  const next = () => ((seed = (seed * 48271) % 2147483647) / 2147483647 - 0.5) * amount;
  return pixels((r, g, b) => [r + next(), g + next(), b + next()])(img);
};
const CONDITIONS = {
  clean: (img) => img,
  'tilted 30': turn(30), 'tilted 60': turn(60), sideways: turn(90), 'upside down': turn(180),
  dark: gain(0.15), 'very dark': gain(0.05), overexposed: gain(2.5), glare: gain(4),
  'low contrast': pixels((r, g, b) => { const v = 110 + 0.15 * (0.3 * r + 0.59 * g + 0.11 * b); return [v, v, v]; }),
  'blue light': pixels((r, g, b) => [r * 0.3, g * 0.5, b * 1.3]),
  negative: pixels((r, g, b) => [255 - r, 255 - g, 255 - b]),
  '1/6 size': shrink(6), '1/8 size': shrink(8), '1/10 size': shrink(10), '1/14 size': shrink(14),
  'blur 3': blur(3), 'blur 5': blur(5), 'blur 7': blur(7),
  'face mask': cover(0.3, 0.55, 0.7, 0.78, [120, 160, 190]), sunglasses: cover(0.33, 0.42, 0.67, 0.51, [15, 15, 15]),
  noise: noise(160),
};

/* ---------- run ---------- */
async function run(dir, pairsFile, models, out, shardSpec, first, people, only) {
  const load = createRequire(path.join(process.cwd(), 'x.js'));
  const ort = load('onnxruntime-node'), jpeg = load('jpeg-js');
  const [shard, shards] = shardSpec.split('/').map(Number);
  const open = async (name) => {
    const s = await ort.InferenceSession.create(path.join(models, `${name}.onnx`), { intraOpNumThreads: 1, logSeverityLevel: 3 });
    return async (data, size) => {
      const r = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, size, size]) });
      return s.outputNames.map((n) => r[n].data);
    };
  };
  const detector = await open('detector'), recogniser = await open('recogniser');
  const template = async (img, flipped) => {
    const faces = await core.findFaces(img, detector);
    if (!faces.length) return null;
    const face = faces[core.mainFace(faces, img.width, img.height)];
    const crop = core.alignForRecognition(img, face.landmarks);
    if (flipped) { // what the recogniser sees if nobody notices that the photo is upside down
      const from = crop.rgb.slice();
      for (let i = 0; i < from.length; i++) crop.rgb[i] = from[from.length - 3 - (i - i % 3) + i % 3];
    }
    const views = [];
    for (const mirror of [false, true]) views.push(core.normalise((await recogniser(core.toPlanar(crop, 127.5, 127.5, mirror), 112))[0]));
    return { quality: core.assess(face, crop), vector: Array.from(core.pool(views), (v) => +v.toFixed(4)) };
  };

  const list = new Map();
  for (const line of fs.readFileSync(pairsFile, 'utf8').split('\n')) {
    const p = line.trim().split('\t');
    if (p.length === 3 && !list.has(p[0])) list.set(p[0], [p[1], p[2]]);
  }
  const mine = [...list].slice(+first, +first + +people).filter((_, i) => i % shards === shard);
  const result = {};
  for (const name of only ? only.split(',') : Object.keys(CONDITIONS)) {
    result[name] = [];
    for (const [who, numbers] of mine) {
      const ruined = [];
      for (const n of numbers) {
        const file = path.join(dir, who, `${who}_${n.padStart(4, '0')}.jpg`);
        ruined.push(await template(CONDITIONS[name](jpeg.decode(fs.readFileSync(file), { useTArray: true }))));
      }
      result[name].push({ who, ruined });
    }
    if (name === 'clean') {
      result.flipped = [];
      for (const [who, [n]] of mine) {
        const file = path.join(dir, who, `${who}_${n.padStart(4, '0')}.jpg`);
        result.flipped.push({ who, ruined: [await template(jpeg.decode(fs.readFileSync(file), { useTArray: true }), true)] });
      }
    }
  }
  fs.writeFileSync(`${out}.${shard}.json`, JSON.stringify(result));
}

/* ---------- read back ---------- */
function read(prefix, shards) {
  const all = {};
  for (let s = 0; s < +shards; s++) {
    for (const [k, rows] of Object.entries(JSON.parse(fs.readFileSync(`${prefix}.${s}.json`)))) (all[k] ??= []).push(...rows);
  }
  return all;
}

function report(prefix, shards) {
  const all = read(prefix, shards);
  const source = fs.readFileSync(path.join(__dirname, '..', 'assets', 'calibration.js'), 'utf8');
  const { unreadable: centres } = JSON.parse(source.slice(source.indexOf('{'), source.lastIndexOf('}') + 1));
  const { threshold } = Decision.levels[Decision.defaultLevel];
  const prepare = (t) => t && { ...t, unreadable: centres.some((c) => core.cosine(c, t.vector) > 0.25) };
  for (const rows of Object.values(all)) for (const r of rows) r.ruined = r.ruined.map(prepare);
  const verdict = (a, b) => Decision.judge(core.cosine(a.vector, b.vector), threshold, {
    poor: [a.quality.poor, b.quality.poor], unreadable: [a.unreadable, b.unreadable],
  }).title;
  const clean = new Map(all.clean.map((r) => [r.who, r.ruined]));
  const percent = (n, of) => `${(100 * n / (of || 1)).toFixed(1)}%`.padStart(7);

  console.log('                 face | same person, one photo ruined | same person, both ruined      | strangers called "Same person"');
  console.log('condition       found |   same unsure  wrong          |   same unsure  wrong          | one ruined      both ruined');
  for (const [name, rows] of Object.entries(all)) {
    if (name === 'flipped') continue;
    const faces = rows.flatMap((r) => r.ruined), found = faces.filter(Boolean).length;
    const tally = (pairs) => {
      const titles = pairs.filter(([a, b]) => a && b).map(([a, b]) => verdict(a, b));
      const same = titles.filter((t) => t === 'Same person').length, wrong = titles.filter((t) => t === 'Different people').length;
      return { n: titles.length, same, text: `${percent(same, titles.length)}${percent(titles.length - same - wrong, titles.length)}${percent(wrong, titles.length)}` };
    };
    const one = tally(rows.map((r) => [clean.get(r.who)[0], r.ruined[1]])), both = tally(rows.map((r) => r.ruined));
    const strangersOne = [], strangersBoth = [];
    rows.forEach((r, i) => rows.forEach((q, j) => {
      if (i !== j) strangersOne.push([clean.get(r.who)[0], q.ruined[1]]);
      if (i < j) for (const a of r.ruined) for (const b of q.ruined) strangersBoth.push([a, b]);
    }));
    const s1 = tally(strangersOne), s2 = tally(strangersBoth);
    console.log(`${name.padEnd(14)}${percent(found, faces.length)} | ${one.text}         | ${both.text}         | ${`${s1.same}/${s1.n}`.padEnd(14)} ${s2.same}/${s2.n}`);
  }
}

function centres(prefix, shards, file) {
  const all = read(prefix, shards);
  const mean = (...names) => core.pool(names.flatMap((n) => all[n].flatMap((r) => r.ruined).filter(Boolean).map((t) => t.vector)));
  const found = [mean('blur 7', '1/14 size'), mean('flipped'), mean('negative'), mean('glare')];
  fs.writeFileSync(file, JSON.stringify(found.map((c) => Array.from(c, (v) => +v.toFixed(4)))));
}

const [, , mode, ...args] = process.argv;
Promise.resolve({ run, report, centres }[mode](...args)).catch((e) => { console.error(e); process.exit(1); });
