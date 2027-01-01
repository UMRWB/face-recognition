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

  /** Give back the memory of a large array now; idle workers are slow to clean up. */
  const release = ({ buffer }) => { if (buffer.byteLength && buffer.transfer) buffer.transfer(0); };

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

  const detector = (tensor, size) => run('detector', tensor, [1, 3, size, size]);

  const handlers = {
    async unpack() {
      const files = {};
      for (const name of Object.keys(packed)) {
        const blob = new Blob(packed[name]);
        packed[name].forEach(release);
        const stream = blob.stream().pipeThrough(new DecompressionStream('gzip'));
        delete packed[name];
        try { files[name] = new Uint8Array(await new Response(stream).arrayBuffer()); } catch {
          throw new Error(`The file assets/${name} is damaged. Download the app again.`);
        }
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
        release(files[`${name}.onnx`]);
      }
      for (const bytes of Object.values(files)) release(bytes);
      if (expected) await selfTest(expected);
    },

    async photo({ image }) {
      const faces = [];
      for (const f of await core.findFaces(image, detector)) {
        const crop = core.alignForRecognition(image, f.landmarks);
        if (crop) faces.push({ ...f, crop, quality: core.assess(f, crop) });
      }
      return { faces, main: core.mainFace(faces, image.width, image.height) };
    },

    /** One camera frame: the most prominent face and whether it looks live. */
    async look({ image }) {
      const { count, face } = await core.findOne(image, detector);
      if (!face) return { count: 0 };
      const crop = core.alignForRecognition(image, face.landmarks);
      const wide = core.alignForLiveness(image, face.landmarks);
      if (!crop || !wide) return { count: 0 };
      const live = wide.outside > 0.3 ? null : (await run('liveness', core.toPlanar(wide, 0, 255, false), [1, 3, 80, 80]))[0][0];
      return { ...face, count, crop, live, quality: core.assess(face, crop) };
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

/** One worker doing one job at a time. Gives up on a job that takes far too long. */
class FaceWorker {
  constructor(source) {
    this.worker = new Worker(source);
    this.job = null;
    this.worker.onmessage = ({ data }) => this.finish(data);
    this.worker.onerror = (e) => this.fail(e.message || 'The recognition engine stopped unexpectedly.');
  }

  finish({ value, error }) {
    if (!this.job) return;
    const { resolve, reject, timer } = this.job;
    clearTimeout(timer);
    this.job = null;
    if (error !== undefined) reject(error instanceof Error ? error : new Error(error)); else resolve(value);
  }

  /** The worker itself is unusable, as opposed to one job having failed. */
  fail(message) {
    this.dead = true;
    this.worker.terminate();
    this.finish({ error: Object.assign(new Error(message), { workerLost: true }) });
  }

  call(type, payload, transfer) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.fail('The recognition engine stopped responding.'), FaceWorker.LIMITS[type] || 20000);
      this.job = { resolve, reject, timer };
      this.worker.postMessage({ type, ...payload }, transfer || []);
    });
  }
}
// Milliseconds; many times what a slow computer needs.
FaceWorker.LIMITS = { unpack: 120000, start: 120000, photo: 30000 };

class FaceEngine {
  constructor() {
    this.core = FaceCoreFactory();
    this.workers = [];
    this.queue = [];
  }

  /** Helpers cost about 200 MB of memory each, so stay modest. */
  static helperCount() {
    const cores = navigator.hardwareConcurrency || 1, memory = navigator.deviceMemory || 4;
    return Math.max(0, Math.min(3, cores - 1, memory >= 8 ? 3 : memory >= 4 ? 2 : 0));
  }

  /** Resolves once faces can be compared; helpers join shortly after. */
  async start(onProgress = () => {}) {
    this.source ??= URL.createObjectURL(new Blob([`(${FaceWorkerMain})((${FaceCoreFactory})());`], { type: 'text/javascript' }));
    const first = new FaceWorker(this.source);
    await FaceAssets.loadAll((part) => first.worker.postMessage({ type: 'asset', ...part }), onProgress);
    const files = await first.call('unpack');
    const { answers, unreadable } = FaceAssets.calibration;
    this.unreadable = unreadable;
    const recognition = ['recogniser', 'shortlister'];
    await first.call('start', { files, names: ['detector', 'liveness', ...recognition], expected: answers });
    this.workers.unshift(first);
    this.next();
    const wanted = FaceEngine.helperCount() + 1 - this.workers.length;
    this.helpers = Promise.all(Array.from({ length: Math.max(0, wanted) }, async () => {
      const helper = new FaceWorker(this.source);
      try {
        await helper.call('start', { files, names: recognition });
        this.workers.push(helper);
        this.next();
      } catch (e) {
        helper.worker.terminate(); // e.g. not enough memory; carry on with fewer
        console.warn('Helper not started:', e.message);
      }
    })).then(() => { for (const { buffer } of Object.values(files)) if (buffer.byteLength && buffer.transfer) buffer.transfer(0); });
  }

  run(type, payload) {
    return new Promise((resolve, reject) => {
      this.queue.push({ type, payload, resolve, reject, tries: 0 });
      this.next();
    });
  }

  /** Hand waiting jobs to idle workers; only the first worker can find faces. */
  next() {
    if (this.restarting) return;
    const [first, ...helpers] = this.workers;
    for (const w of [...helpers, first]) {
      if (!w || w.job) continue;
      // The first worker leaves recognition to the helpers while the camera needs it.
      const i = this.queue.findIndex((j) => (j.type !== 'embed' ? w === first : w !== first || !helpers.length || !this.cameraOn));
      if (i < 0) continue;
      const [job] = this.queue.splice(i, 1);
      w.call(job.type, job.payload).then(job.resolve, (e) => {
        if (!e.workerLost) return job.reject(e);
        this.replace(w);
        // Try once more elsewhere, unless this job may be what broke the worker.
        if (job.tries++) job.reject(e); else this.queue.unshift(job);
      }).finally(() => this.next());
    }
  }

  /** Carry on without a lost helper; without the first worker, start a new one. */
  replace(lost) {
    const wasFirst = lost === this.workers[0];
    this.workers = this.workers.filter((w) => w !== lost);
    if (!wasFirst) return;
    console.warn('Restarting the recognition engine.');
    this.restarting = true;
    this.start().then(() => { this.restarting = false; this.next(); }, (e) => {
      this.restarting = false;
      for (const job of this.queue.splice(0)) job.reject(e);
    });
  }

  /** Drop waiting work for a photo that was removed. */
  forget(image, faces) {
    const crops = new Set((faces || []).map((f) => f.crop));
    this.queue = this.queue.filter((j) => {
      const unwanted = j.type === 'photo' ? j.payload.image === image : crops.has(j.payload.crop);
      if (unwanted) j.reject(new Error('No longer needed.'));
      return !unwanted;
    });
  }

  photo(image) { return this.run('photo', { image }); }
  look(image) { return this.run('look', { image }); }
  embed(crop, mirror) { return this.run('embed', { model: 'recogniser', crop, mirror }); }

  /** Full-accuracy template of a face from photo(): the face and its mirror image, pooled. */
  template(face) {
    face.template ??= Promise.all([this.embed(face.crop, false), this.embed(face.crop, true)]).then(this.core.pool);
    return face.template;
  }

  /**
   * True if the recogniser could not make sense of a face. Such faces gather
   * around a few points and so resemble each other, whoever they are; see
   * Deng et al., "Harnessing Unrecognizable Faces", WACV 2023.
   */
  isUnreadable(template) {
    return this.unreadable.some((centre) => this.core.cosine(centre, template) > 0.25);
  }

  /** Quick template from the small model, good enough to shortlist. */
  sketch(face) {
    face.sketch ??= this.run('embed', { model: 'shortlister', crop: face.crop, mirror: false });
    return face.sketch;
  }

  /**
   * Most similar pair between two lists of faces: { score, i, j, comparisons, unreadable }.
   * Faces the recogniser cannot read are only used when there is nothing else.
   * With many pairs, the small model picks a shortlist for the accurate one.
   */
  async closest(xs, ys) {
    const { cosine } = this.core;
    let pairs = xs.flatMap((_, i) => ys.map((_, j) => ({ i, j })));
    const comparisons = pairs.length;
    if (comparisons > FaceEngine.SHORTLIST) {
      const [a, b] = await Promise.all([xs, ys].map((list) => Promise.all(list.map((f) => this.sketch(f)))));
      // Two poor faces resemble each other by accident; do not let them crowd out the others.
      for (const p of pairs) p.score = cosine(a[p.i], b[p.j]) - (xs[p.i].quality.poor && ys[p.j].quality.poor ? 0.15 : 0);
      pairs = pairs.sort((p, q) => q.score - p.score).slice(0, FaceEngine.SHORTLIST);
    }
    await Promise.all(pairs.map(async (p) => {
      const [x, y] = await Promise.all([this.template(xs[p.i]), this.template(ys[p.j])]);
      p.score = cosine(x, y);
      p.unreadable = [this.isUnreadable(x), this.isUnreadable(y)];
    }));
    const readable = pairs.filter((p) => !p.unreadable.includes(true));
    return { ...(readable.length ? readable : pairs).reduce((p, q) => (q.score > p.score ? q : p)), comparisons };
  }
}
FaceEngine.SHORTLIST = 5;
