/*
 * Development only. Turns models and the ONNX runtime into plain .js files.
 *
 *   node tools/pack-assets.js <models dir> <onnxruntime-web dist dir>
 *
 * A page opened straight from disk (file://) may not fetch() its neighbours but
 * may load them with <script>, so every binary is gzipped, base64-encoded and
 * cut into script files of at most ~16 MB that call FaceAssets.add().
 */
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const [, , models, ort] = process.argv;
const out = path.join(__dirname, '..', 'assets');
const PART = 12 * 1024 * 1024; // divisible by 3, so parts decode independently
const sources = {
  // CPU-only runtime (much faster on the CPU) and the one with WebGPU support.
  'cpu-ort.js': path.join(ort, 'ort.wasm.min.js'),
  'cpu-glue.mjs': path.join(ort, 'ort-wasm-simd-threaded.mjs'),
  'cpu-ort.wasm': path.join(ort, 'ort-wasm-simd-threaded.wasm'),
  'gpu-ort.js': path.join(ort, 'ort.webgpu.min.js'),
  'gpu-glue.mjs': path.join(ort, 'ort-wasm-simd-threaded.asyncify.mjs'),
  'gpu-ort.wasm': path.join(ort, 'ort-wasm-simd-threaded.asyncify.wasm'),
  'detector.onnx': path.join(models, 'detector.onnx'),
  'recogniser.onnx': path.join(models, 'recogniser.onnx'),
  'liveness.onnx': path.join(models, 'liveness.onnx'),
};

fs.mkdirSync(out, { recursive: true });
for (const f of fs.readdirSync(out)) if (/\.\d+\.js$|^manifest\.js$/.test(f)) fs.unlinkSync(path.join(out, f));
const manifest = {};
for (const [name, file] of Object.entries(sources)) {
  const raw = fs.readFileSync(file);
  const gz = zlib.gzipSync(raw, { level: 9 });
  const parts = Math.ceil(gz.length / PART);
  manifest[name] = { bytes: raw.length, packed: gz.length, parts };
  for (let i = 0; i < parts; i++) {
    const text = gz.subarray(i * PART, (i + 1) * PART).toString('base64');
    fs.writeFileSync(path.join(out, `${name}.${i}.js`), `FaceAssets.add(${JSON.stringify(name)},${i},"${text}");\n`);
  }
  console.log(`${name}: ${(raw.length / 1e6).toFixed(1)} MB -> ${(gz.length / 1e6).toFixed(1)} MB in ${parts} part(s)`);
}
fs.writeFileSync(path.join(out, 'manifest.js'), `FaceAssets.manifest = ${JSON.stringify(manifest, null, 2)};\n`);
