/*
 * Development only. Scores the embeddings written by lfw-embed.js:
 * official 10-fold accuracy, then error rates over every possible pair.
 *
 *   node tools/lfw-score.js <pairs.txt> <out prefix> <shards>
 */
const fs = require('fs');
const core = require('../js/core.js');
const [, , pairsFile, prefix, shards] = process.argv;

const DIM = 512;
const plain = new Map(), pooled = new Map(), quality = [];
let missing = 0;
for (let s = 0; s < +shards; s++) {
  const index = JSON.parse(fs.readFileSync(`${prefix}.${s}.json`));
  const buf = fs.readFileSync(`${prefix}.${s}.bin`);
  const all = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
  let k = 0;
  // Two views per model; with several models, only the first is scored.
  const step = all.length / index.filter((r) => r.found).length;
  for (const row of index) {
    if (!row.found) { missing++; continue; }
    const a = core.normalise(all.subarray(k, k + DIM)), b = core.normalise(all.subarray(k + DIM, k + 2 * DIM));
    k += step;
    plain.set(row.name, a); pooled.set(row.name, core.pool([a, b]));
    quality.push(row);
  }
}
console.log(`${plain.size} faces, ${missing} images without a face`);

const file = (n, i) => `${n}/${n}_${String(i).padStart(4, '0')}`;
const pairs = fs.readFileSync(pairsFile, 'utf8').trim().split('\n').slice(1).map((l) => {
  const p = l.trim().split('\t');
  return p.length === 3 ? [file(p[0], p[1]), file(p[0], p[2]), 1] : [file(p[0], p[1]), file(p[2], p[3]), 0];
});
let official;
for (const [label, set] of [['single view', plain], ['with mirrored view', pooled]]) {
  const scores = pairs.map(([x, y]) => (set.has(x) && set.has(y) ? core.cosine(set.get(x), set.get(y)) : -1));
  const folds = [];
  for (let f = 0; f < 10; f++) {
    let best = 0, bestRight = -1;
    for (let t = -0.2; t < 0.8; t += 0.005) {
      let right = 0;
      pairs.forEach((p, i) => { if (Math.floor(i / 600) !== f && (scores[i] >= t) === !!p[2]) right++; });
      if (right > bestRight) { bestRight = right; best = t; }
    }
    let right = 0;
    for (let i = f * 600; i < (f + 1) * 600; i++) if ((scores[i] >= best) === !!pairs[i][2]) right++;
    folds.push(right / 600);
  }
  const mean = folds.reduce((a, b) => a + b) / 10;
  console.log(`LFW 10-fold accuracy, ${label}: ${(mean * 100).toFixed(2)}%`);
  if (set === pooled) {
    official = pairs.map((p, i) => [p[2], scores[i]]);
    for (const t of [0.2, 0.25, 0.3, 0.35, 0.4]) {
      const miss = pairs.filter((p, i) => p[2] && scores[i] < t).length, wrong = pairs.filter((p, i) => !p[2] && scores[i] >= t).length;
      console.log(`  threshold ${t}: ${wrong} of 3000 different-person pairs accepted, ${miss} of 3000 same-person pairs missed`);
    }
    console.log('  errors at 0.25:', JSON.stringify(pairs.map((p, i) => [...p, +scores[i].toFixed(3)]).filter((p) => (p[3] >= 0.25) !== !!p[2])));
  }
}

const names = [...pooled.keys()], vecs = names.map((n) => pooled.get(n)), who = names.map((n) => n.split('/')[0]);
const BINS = 2000, diff = new Float64Array(BINS), same = new Float64Array(BINS), top = [];
for (let i = 0; i < vecs.length; i++) {
  for (let j = i + 1; j < vecs.length; j++) {
    const s = core.cosine(vecs[i], vecs[j]);
    const b = Math.max(0, Math.min(BINS - 1, Math.floor((s + 1) / 2 * BINS)));
    if (who[i] === who[j]) same[b]++;
    else { diff[b]++; if (s > 0.35) top.push([+s.toFixed(3), names[i], names[j]]); }
  }
}
const sum = (h) => h.reduce((a, b) => a + b);
const tail = (h, t) => { let n = 0; for (let b = Math.round((t + 1) / 2 * BINS); b < BINS; b++) n += h[b]; return n; };
const nd = sum(diff), ns = sum(same);
const { levels } = new Function(`${fs.readFileSync(require.resolve('../js/decision.js'), 'utf8')}; return FaceDecision;`)();
console.log(`\nAll pairs: ${nd} different-person, ${ns} same-person`);
for (let t = 0.1; t < 0.56; t += 0.05) console.log(`  ${t.toFixed(2)}: false match ${(tail(diff, t) / nd).toExponential(2)} (${tail(diff, t)}), missed ${(100 - tail(same, t) / ns * 100).toFixed(2)}%`);
for (const [k, { threshold: t }] of Object.entries(levels)) console.log(`  ${k} (${t}): 1 false match in ${Math.round(nd / tail(diff, t))}, missed ${(100 - tail(same, t) / ns * 100).toFixed(2)}%, official pairs missed ${official.filter(([m, v]) => m && v < t).length}, accepted ${official.filter(([m, v]) => !m && v >= t).length}`);
console.log('highest-scoring different-person pairs:', top.sort((a, b) => b[0] - a[0]).length); top.slice(0, 25).forEach((t) => console.log('  ', t.join('  ')));
const q = (k, p) => quality.map((r) => r[k]).sort((a, b) => a - b)[Math.floor(p * quality.length)].toFixed(2);
for (const k of ['eyeDistance', 'turn', 'brightness', 'sharpness']) console.log(`${k}: 1% ${q(k, 0.01)}, 5% ${q(k, 0.05)}, median ${q(k, 0.5)}, 95% ${q(k, 0.95)}, 99% ${q(k, 0.99)}`);
