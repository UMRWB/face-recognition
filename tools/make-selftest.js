/*
 * Development only. Records what the models must answer for the probe input used
 * by selfTest() in js/engine.js.   node tools/make-selftest.js <models dir>
 */
const fs = require('fs');
const path = require('path');
const { createRequire } = require('module');
const ort = createRequire(path.join(process.cwd(), 'x.js'))('onnxruntime-node');
const core = require('../js/core.js');

const probe = (size) => Float32Array.from({ length: 3 * size * size }, (_, i) => Math.sin(i * 0.013) * Math.cos(i * 0.00071));
const run = async (file, size) => {
  const s = await ort.InferenceSession.create(path.join(process.argv[2], file));
  const r = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', probe(size), [1, 3, size, size]) });
  return s.outputNames.map((n) => Array.from(core.normalise(r[n].data), (v) => +v.toFixed(5)));
};
(async () => {
  const embedding = (await run('recogniser.onnx', 112))[0];
  const boxes = (await run('detector.onnx', 320))[5];
  fs.writeFileSync(path.join(__dirname, '..', 'assets', 'selftest.js'), `FaceAssets.selfTest = ${JSON.stringify({ embedding, boxes })};\n`);
})();
