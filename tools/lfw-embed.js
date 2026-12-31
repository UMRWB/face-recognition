/*
 * Development only. Runs the app's own js/core.js over the images named in the
 * LFW pairs file and stores one embedding per image, model and mirror state.
 *
 * With DEGRADE=1 every photo is first ruined on purpose: a quarter of the
 * resolution (eyes about 10 pixels apart) plus noise.
 *
 *   [DEGRADE=1] node tools/lfw-embed.js <lfw dir> <pairs.txt> <detector.onnx> <out prefix> <shard>/<shards> <limit|0> <recogniser.onnx>...
 *
 * Needs: npm i onnxruntime-node jpeg-js
 */
const fs = require('fs');
const path = require('path');
const { createRequire } = require('module');
const load = createRequire(path.join(process.cwd(), 'x.js'));
const ort = load('onnxruntime-node');
const jpeg = load('jpeg-js');
const core = require('../js/core.js');

const [, , dir, pairsFile, detPath, out, shardSpec, limit, ...recPaths] = process.argv;
const [shard, shards] = shardSpec.split('/').map(Number);

function imageList() {
  const pad = (n) => String(n).padStart(4, '0');
  const names = new Set();
  for (const line of fs.readFileSync(pairsFile, 'utf8').trim().split('\n').slice(1)) {
    const p = line.trim().split('\t');
    if (p.length === 3) { names.add(`${p[0]}/${p[0]}_${pad(p[1])}`); names.add(`${p[0]}/${p[0]}_${pad(p[2])}`); }
    if (p.length === 4) { names.add(`${p[0]}/${p[0]}_${pad(p[1])}`); names.add(`${p[2]}/${p[2]}_${pad(p[3])}`); }
  }
  return [...names].sort();
}

/** Shrink 4x, enlarge again and add repeatable noise. */
function degrade(img) {
  const f = 4, w = img.width / f | 0, h = img.height / f | 0;
  const small = core.resample(img, w, h), big = core.resample(small, img.width, img.height);
  let seed = 7;
  for (let i = 0; i < big.data.length; i++) {
    if (i % 4 === 3) continue;
    seed = (seed * 1103515245 + 12345) % 2147483648;
    big.data[i] += (seed / 2147483648 - 0.5) * 24;
  }
  return big;
}

(async () => {
  const opts = { intraOpNumThreads: 1, interOpNumThreads: 1, logSeverityLevel: 3 };
  const det = await ort.InferenceSession.create(detPath, opts);
  const recs = [];
  for (const p of recPaths) recs.push(await ort.InferenceSession.create(p, opts));
  let names = imageList().filter((_, i) => i % shards === shard);
  if (+limit) names = names.slice(0, +limit);

  const index = [], vectors = [];
  const started = Date.now();
  for (const name of names) {
    const photo = jpeg.decode(fs.readFileSync(path.join(dir, name + '.jpg')), { useTArray: true });
    const img = process.env.DEGRADE ? degrade(photo) : photo;
    const candidates = [];
    for (const [canvas, content] of [[320, 320], [256, 192]]) {
      const box = core.letterbox(img, canvas, content);
      const r = await det.run({ [det.inputNames[0]]: new ort.Tensor('float32', box.tensor, [1, 3, canvas, canvas]) });
      candidates.push(...core.decodeDetections(det.outputNames.map((n) => r[n].data), box, 0.5));
      if (candidates.length) break;
    }
    const faces = core.nms(candidates, 0.4);
    const main = core.mainFace(faces, img.width, img.height);
    if (main < 0) { index.push({ name, found: false }); continue; }
    const crop = core.alignForRecognition(img, faces[main].landmarks);
    index.push({ name, found: true, ...core.assess(faces[main], crop) });
    for (const rec of recs) {
      for (const mirror of [false, true]) {
        const t = new ort.Tensor('float32', core.toPlanar(crop, 127.5, 127.5, mirror), [1, 3, 112, 112]);
        const v = (await rec.run({ [rec.inputNames[0]]: t }))[rec.outputNames[0]].data;
        vectors.push(Buffer.from(Float32Array.from(v).buffer));
      }
    }
  }
  fs.writeFileSync(`${out}.${shard}.json`, JSON.stringify(index));
  fs.writeFileSync(`${out}.${shard}.bin`, Buffer.concat(vectors));
  console.log(`shard ${shard}: ${names.length} images, ${index.filter((r) => !r.found).length} without a face, ${((Date.now() - started) / names.length).toFixed(0)} ms/image`);
})();
