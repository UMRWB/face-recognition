/*
 * Development only. Writes assets/calibration.js:
 *   answers     what the models must say for the probe input of selfTest() in js/engine.js
 *   unreadable  where faces the recogniser cannot read end up (see tools/stress.js)
 *
 *   node tools/make-calibration.js <models dir> <centres.json>
 */
const fs = require('fs');
const path = require('path');
const { createRequire } = require('module');
const ort = createRequire(path.join(process.cwd(), 'x.js'))('onnxruntime-node');
const core = require('../js/core.js');

(async () => {
  const expected = {};
  for (const [name, size, output] of [['recogniser', 112, 0], ['shortlister', 112, 0], ['detector', 320, 5]]) {
    const s = await ort.InferenceSession.create(path.join(process.argv[2], `${name}.onnx`), { logSeverityLevel: 3 });
    const data = Float32Array.from({ length: 3 * size * size }, (_, i) => Math.sin(i * 0.013) * Math.cos(i * 0.00071));
    const r = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, size, size]) });
    expected[name] = { size, output, values: Array.from(core.normalise(r[s.outputNames[output]].data), (v) => +v.toFixed(4)) };
  }
  fs.writeFileSync(path.join(__dirname, '..', 'assets', 'calibration.js'), `FaceAssets.calibration = ${JSON.stringify({ answers: expected, unreadable: JSON.parse(fs.readFileSync(process.argv[3])) })};\n`);
})();
