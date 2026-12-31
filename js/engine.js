/*
 * The recognition engine. The models run in Web Workers: one that finds faces
 * and, on computers with enough cores, helpers that recognise several at once.
 * (Pages opened from disk get no shared memory, so one model cannot be spread
 * over several threads; independent workers are the way to use the cores.)
 *
 * FaceWorkerMain is never called on the page; its source is injected into the
 * workers together with FaceCoreFactory (see js/core.js).
 */
function FaceWorkerMain(core) {
  'use strict';
  const packed = {};
  const models = {};
  let ort;

  /** Undo encode() in tools/pack-assets.js: 15 bits per character. */
  function decode(text, length) {
    const out = new Uint8Array(length);
    let bits = 0, held = 0, at = 0;
    for (let i = 0; i < text.length && at < length; i++) {
      held = (held << 15) | (text.charCodeAt(i) - 0x3400);
      bits += 15;
      while (bits >= 8 && at < length) {
        bits -= 8;
        out[at++] = held >> bits;
      }
      held &= (1 << bits) - 1;
    }
    return out;
  }

  async function run(name, data, shape) {
    const session = models[name];
    const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', data, shape) });
    return session.outputNames.map((n) => result[n].data);
  }

  /** Same fixed input, same answer? Catches damaged files and browser faults. */
  async function selfTest(expected) {
    for (const [name, { size, output, values }] of Object.entries(expected)) {
      const data = new Float32Array(3 * size * size);
      for (let i = 0; i < data.length; i++) data[i] = Math.sin(i * 0.013) * Math.cos(i * 0.00071);
      const answer = (await run(name, data, [1, 3, size, size]))[output];
      const agreement = core.cosine(core.normalise(answer), core.normalise(values));
      if (!(agreement > 0.995)) throw new Error(`self-test failed for the ${name} (agreement ${agreement.toFixed(4)})`);
    }
  }

  /** Try each detector scale in turn until one finds a face. */
  async function detect(image, scales) {
    for (const [canvas, content] of scales) {
      const box = core.letterbox(image, canvas, content);
      const outputs = await run('detector', box.tensor, [1, 3, canvas, canvas]);
      const faces = core.nms(core.decodeDetections(outputs, box, 0.5), 0.4);
      if (faces.length) return faces;
    }
    return [];
  }

  // [detector input size, size of the image within it]. Tight close-ups are only
  // found when shrunk with room around them; tiny faces need the largest input.
  const PHOTO_SCALES = [[640, 640], [320, 192], [1280, 1280]];
  const CAMERA_SCALES = [[320, 320], [640, 640], [320, 192]];

  /** Every face in a photo. Group shots get a second, finer look for small faces. */
  async function detectAll(image) {
    const faces = await detect(image, PHOTO_SCALES);
    const long = Math.max(image.width, image.height);
    const biggest = Math.max(0, ...faces.map((f) => f.box[3] - f.box[1]));
    if (!faces.length || long <= 640 || (faces.length === 1 && biggest > long * 0.2)) return faces;
    return core.nms([...faces, ...await detect(image, [[1280, 1280]])], 0.4);
  }

  const handlers = {
    async unpack() {
      const files = {};
      for (const name of Object.keys(packed)) {
        const stream = new Blob(packed[name]).stream().pipeThrough(new DecompressionStream('gzip'));
        delete packed[name];
        files[name] = new Uint8Array(await new Response(stream).arrayBuffer());
      }
      return files;
    },

    async start({ files, names, expected }) {
      const url = (bytes) => URL.createObjectURL(new Blob([bytes], { type: 'text/javascript' }));
      importScripts(url(files['ort.js']));
      ort = self.ort;
      ort.env.logLevel = 'error';
      ort.env.wasm.wasmBinary = files['ort.wasm'].buffer;
      ort.env.wasm.wasmPaths = { mjs: url(files['ort-glue.mjs']) };
      ort.env.wasm.numThreads = 1;
      for (const name of names) {
        models[name] = await ort.InferenceSession.create(files[`${name}.onnx`], {
          executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3,
        });
        delete files[`${name}.onnx`];
      }
      if (expected) await selfTest(expected);
    },

    async photo({ image }) {
      const faces = [];
      for (const f of await detectAll(image)) {
        const crop = core.alignForRecognition(image, f.landmarks);
        if (crop) faces.push({ ...f, crop, quality: core.assess(f, crop) });
      }
      return { faces, main: core.mainFace(faces, image.width, image.height) };
    },

    /** One camera frame: the most prominent face and whether it looks live. */
    async look({ image }) {
      const faces = await detect(image, CAMERA_SCALES);
      const main = core.mainFace(faces, image.width, image.height);
      if (main < 0) return { count: 0 };
      const face = faces[main];
      const crop = core.alignForRecognition(image, face.landmarks);
      const wide = core.alignForLiveness(image, face.landmarks);
      if (!crop || !wide) return { count: 0 };
      const live = wide.outside > 0.3 ? null : (await run('liveness', core.toPlanar(wide, 0, 255, false), [1, 3, 80, 80]))[0][0];
      return { ...face, count: faces.length, crop, live, quality: core.assess(face, crop) };
    },

    async embed({ model, crop, mirror }) {
      return core.normalise((await run(model, core.toPlanar(crop, 127.5, 127.5, mirror), [1, 3, 112, 112]))[0]);
    },
  };

  self.onmessage = async ({ data }) => {
    if (data.type === 'asset') {
      (packed[data.name] = packed[data.name] || [])[data.part] = decode(data.text, data.length);
      return;
    }
    try {
      self.postMessage({ value: await handlers[data.type](data) });
    } catch (e) {
      self.postMessage({ error: String(e && e.message || e) });
    }
  };
}

/** One worker doing one job at a time. */
class FaceWorker {
  constructor(source) {
    this.worker = new Worker(source);
    this.job = null;
    this.worker.onmessage = ({ data }) => this.finish(data);
    this.worker.onerror = (e) => { if (this.job) this.finish({ error: e.message || 'The recognition engine stopped unexpectedly.' }); };
  }

  finish({ value, error }) {
    const { resolve, reject } = this.job;
    this.job = null;
    if (error !== undefined) reject(new Error(error)); else resolve(value);
  }

  call(type, payload, transfer) {
    return new Promise((resolve, reject) => {
      this.job = { resolve, reject };
      this.worker.postMessage({ type, ...payload }, transfer || []);
    });
  }
}

class FaceEngine {
  constructor() {
    this.core = FaceCoreFactory();
    this.workers = [];
    this.queue = [];
  }

  /** Helpers cost about 150 MB of memory each, so stay modest. */
  static helperCount() {
    const cores = navigator.hardwareConcurrency || 1, memory = navigator.deviceMemory || 4;
    return Math.max(0, Math.min(3, cores - 1, memory >= 8 ? 3 : memory >= 4 ? 2 : 0));
  }

  /** Resolves once faces can be compared; helpers join shortly after. */
  async start(onProgress) {
    const source = URL.createObjectURL(new Blob([`(${FaceWorkerMain})((${FaceCoreFactory})());`], { type: 'text/javascript' }));
    const first = new FaceWorker(source);
    await FaceAssets.loadAll((part) => first.worker.postMessage({ type: 'asset', ...part }), onProgress);
    const files = await first.call('unpack');
    const recognition = ['recogniser', 'shortlister'];
    await first.call('start', { files, names: ['detector', 'liveness', ...recognition], expected: FaceAssets.selfTest });
    this.workers.push(first);
    this.next();
    this.helpers = Promise.all(Array.from({ length: FaceEngine.helperCount() }, async () => {
      const helper = new FaceWorker(source);
      try {
        await helper.call('start', { files, names: recognition });
        this.workers.push(helper);
        this.next();
      } catch (e) {
        helper.worker.terminate(); // e.g. not enough memory; carry on with fewer
        console.warn('Helper not started:', e.message);
      }
    }));
  }

  run(type, payload, transfer) {
    return new Promise((resolve, reject) => {
      this.queue.push({ type, payload, transfer, resolve, reject });
      this.next();
    });
  }

  /** Hand waiting jobs to idle workers; only the first worker can find faces. */
  next() {
    const [first, ...helpers] = this.workers;
    for (const w of [...helpers, first]) {
      if (!w || w.job) continue;
      // The first worker leaves recognition to the helpers while the camera needs it.
      const i = this.queue.findIndex((j) => (j.type !== 'embed' ? w === first : w !== first || !helpers.length || !this.cameraOn));
      if (i < 0) continue;
      const [{ type, payload, transfer, resolve, reject }] = this.queue.splice(i, 1);
      w.call(type, payload, transfer).then(resolve, reject).finally(() => this.next());
    }
  }

  photo(image) { return this.run('photo', { image }, [image.data.buffer]); }
  look(image) { return this.run('look', { image }, [image.data.buffer]); }
  embed(crop, mirror) { return this.run('embed', { model: 'recogniser', crop, mirror }); }

  /** Full-accuracy template of a face from photo(): the face and its mirror image, pooled. */
  template(face) {
    face.template ??= Promise.all([this.embed(face.crop, false), this.embed(face.crop, true)]).then(this.core.pool);
    return face.template;
  }

  /** Quick template from the small model, good enough to shortlist. */
  sketch(face) {
    face.sketch ??= this.run('embed', { model: 'shortlister', crop: face.crop, mirror: false });
    return face.sketch;
  }

  /**
   * Most similar pair between two lists of faces: { score, i, j, comparisons }.
   * With many pairs, the small model picks a shortlist for the accurate one.
   */
  async closest(xs, ys) {
    const { cosine } = this.core;
    let pairs = xs.flatMap((_, i) => ys.map((_, j) => ({ i, j })));
    const comparisons = pairs.length;
    if (comparisons > FaceEngine.SHORTLIST) {
      const [a, b] = await Promise.all([xs, ys].map((list) => Promise.all(list.map((f) => this.sketch(f)))));
      for (const p of pairs) p.score = cosine(a[p.i], b[p.j]);
      pairs = pairs.sort((p, q) => q.score - p.score).slice(0, FaceEngine.SHORTLIST);
    }
    await Promise.all(pairs.map(async (p) => {
      const [x, y] = await Promise.all([this.template(xs[p.i]), this.template(ys[p.j])]);
      p.score = cosine(x, y);
    }));
    return { ...pairs.reduce((p, q) => (q.score > p.score ? q : p)), comparisons };
  }
}
FaceEngine.SHORTLIST = 5;
