/*
 * Development only. Turns models and the ONNX runtime into plain .js files.
 *
 *   node tools/pack-assets.js <models dir> <onnxruntime-web dist dir>
 *
 * A page opened straight from disk (file://) may not fetch() its neighbours but
 * may load them with <script>, so every binary is gzipped and written into
 * scripts that call FaceAssets.add(). The bytes are stored 15 bits at a time as
 * characters U+3400..U+B3FF in UTF-16 files, which costs 7% instead of
 * base64's 33%. The byte order mark makes browsers read them correctly
 * whatever the server says.
 */
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const [, , models, ort] = process.argv;
const out = path.join(__dirname, '..', 'assets');
const PART = 15 * 1024 * 1024; // divisible by 15, so parts decode independently
const sources = {
  'ort.js': path.join(ort, 'ort.wasm.min.js'),
  'ort-glue.mjs': path.join(ort, 'ort-wasm-simd-threaded.mjs'),
  'ort.wasm': path.join(ort, 'ort-wasm-simd-threaded.wasm'),
  'detector.onnx': path.join(models, 'detector.onnx'),
  'recogniser.onnx': path.join(models, 'recogniser.onnx'),
  'shortlister.onnx': path.join(models, 'shortlister.onnx'),
  'liveness.onnx': path.join(models, 'liveness.onnx'),
};

function encode(bytes) {
  const chars = Buffer.alloc(Math.ceil(bytes.length * 8 / 15) * 2);
  let bits = 0, held = 0, at = 0;
  const put = (v) => { at = chars.writeUInt16LE(0x3400 + v, at); };
  for (const b of bytes) {
    held = (held << 8) | b;
    bits += 8;
    if (bits >= 15) {
      bits -= 15;
      put(held >> bits);
      held &= (1 << bits) - 1;
    }
  }
  if (bits) put(held << (15 - bits));
  return chars;
}

fs.mkdirSync(out, { recursive: true });
for (const f of fs.readdirSync(out)) if (/\.\d+\.js$|^manifest\.js$/.test(f)) fs.unlinkSync(path.join(out, f));
const manifest = {};
for (const [name, file] of Object.entries(sources)) {
  const raw = fs.readFileSync(file);
  const gz = zlib.gzipSync(raw, { level: 9 });
  const parts = Math.ceil(gz.length / PART);
  manifest[name] = { parts, packed: gz.length };
  for (let i = 0; i < parts; i++) {
    const piece = gz.subarray(i * PART, (i + 1) * PART);
    fs.writeFileSync(path.join(out, `${name}.${i}.js`), Buffer.concat([
      Buffer.from(`\ufeffFaceAssets.add(${JSON.stringify(name)},${i},${piece.length},"`, 'utf16le'),
      encode(piece),
      Buffer.from('");\n', 'utf16le'),
    ]));
  }
  console.log(`${name}: ${(raw.length / 1e6).toFixed(1)} MB -> ${(gz.length / 1e6).toFixed(1)} MB in ${parts} part(s)`);
}
fs.writeFileSync(path.join(out, 'manifest.js'), `FaceAssets.manifest = ${JSON.stringify(manifest, null, 2)};\n`);
