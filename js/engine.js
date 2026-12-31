/*
 * The recognition engine: runs in a Web Worker so the page stays responsive.
 * FaceWorkerMain is never called on the page; its source is injected into the
 * worker together with FaceCoreFactory (see js/core.js).
 */
function FaceWorkerMain(core) {
  'use strict';
  const packed = {};
  const slots = {};
  let ort, detector, recogniser, liveness, backend;

  function decode(base64) {
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(base64);
    const text = atob(base64);
    const out = new Uint8Array(text.length);
    for (let i = 0; i < out.length; i++) out[i] = text.charCodeAt(i);
    return out;
  }

  async function unpack(name) {
    const stream = new Blob(packed[name]).stream().pipeThrough(new DecompressionStream('gzip'));
    delete packed[name];
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  async function run(session, data, shape) {
    const input = new ort.Tensor('float32', data, shape);
    const result = await session.run({ [session.inputNames[0]]: input });
    return session.outputNames.map((n) => result[n].data);
  }
  const runRecogniser = async (data) => (await run(recogniser, data, [1, 3, 112, 112]))[0];

  /** Same fixed input, same answer? Catches damaged files and faulty GPU drivers. */
  async function selfTest(expected) {
    const probe = (size) => {
      const data = new Float32Array(3 * size * size);
      for (let i = 0; i < data.length; i++) data[i] = Math.sin(i * 0.013) * Math.cos(i * 0.00071);
      return data;
    };
    const embedding = core.normalise(await runRecogniser(probe(112)));
    const boxes = core.normalise((await run(detector, probe(320), [1, 3, 320, 320]))[5]);
    const worst = Math.min(
      core.cosine(embedding, core.normalise(expected.embedding)),
      core.cosine(boxes, core.normalise(expected.boxes)),
    );
    if (!(worst > 0.999)) throw new Error(`self-test failed (agreement ${worst.toFixed(4)})`);
  }

  async function start({ expected, target }) {
    const url = (bytes) => URL.createObjectURL(new Blob([bytes], { type: 'text/javascript' }));
    importScripts(url(await unpack(`${target}-ort.js`)));
    ort = self.ort;
    ort.env.logLevel = 'error';
    ort.env.wasm.wasmBinary = (await unpack(`${target}-ort.wasm`)).buffer;
    ort.env.wasm.wasmPaths = { mjs: url(await unpack(`${target}-glue.mjs`)) };
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, self.navigator.hardwareConcurrency || 1) : 1;

    const open = async (name, provider) => ort.InferenceSession.create(await unpack(name), {
      executionProviders: [provider], graphOptimizationLevel: 'all', logSeverityLevel: 3,
    });
    backend = target;
    const provider = target === 'gpu' ? 'webgpu' : 'wasm';
    detector = await open('detector.onnx', provider);
    recogniser = await open('recogniser.onnx', provider);
    liveness = await open('liveness.onnx', 'wasm');
    await selfTest(expected); // the first run also compiles the GPU programs, so time a second one
    if (target === 'gpu') {
      const began = performance.now();
      await selfTest(expected);
      const took = performance.now() - began;
      if (took > 1500) throw new Error(`too slow (${Math.round(took)} ms)`);
    }
  }

  /** Try each detector scale in turn until one finds a face. */
  async function detect(image, scales) {
    for (const [canvas, content] of scales) {
      const box = core.letterbox(image, canvas, content);
      const outputs = await run(detector, box.tensor, [1, 3, canvas, canvas]);
      const faces = core.nms(core.decodeDetections(outputs, box, 0.5), 0.4);
      if (faces.length) return faces;
    }
    return [];
  }

  // [detector input size, size of the image within it]. Tight close-ups are only
  // found when shrunk with room around them; tiny faces need the largest input.
  const PHOTO_SCALES = [[640, 640], [320, 192], [1280, 1280]];

  /** Every face in a photo. Group shots get a second, finer look for small faces. */
  async function detectAll(image) {
    const faces = await detect(image, PHOTO_SCALES);
    const long = Math.max(image.width, image.height);
    const biggest = Math.max(0, ...faces.map((f) => f.box[3] - f.box[1]));
    if (!faces.length || long <= 640 || (faces.length === 1 && biggest > long * 0.2)) return faces;
    return core.nms([...faces, ...await detect(image, [[1280, 1280]])], 0.4);
  }
  const cameraScales = () => (backend === 'gpu' ? [[640, 640], [320, 192]] : [[320, 320], [320, 192]]);

  const embed = async (crop, mirror) => core.normalise(await runRecogniser(core.toPlanar(crop, 127.5, 127.5, mirror)));

  const handlers = {
    start,

    async photo({ slot, image }) {
      delete slots[slot];
      const faces = await detectAll(image);
      const out = [];
      for (const f of faces) {
        const crop = core.alignForRecognition(image, f.landmarks);
        if (crop) out.push({ ...f, crop, quality: core.assess(f, crop) });
      }
      slots[slot] = out;
      return {
        main: core.mainFace(out, image.width, image.height),
        faces: out.map(({ box, score, landmarks, quality }) => ({ box, score, landmarks, quality })),
      };
    },

    /**
     * Template of one face found by `photo`: the face and its mirror image, pooled.
     * In a crowd the mirror image is skipped: half the wait, nearly the same accuracy.
     */
    async template({ slot, index }) {
      const face = slots[slot] && slots[slot][index];
      if (!face) throw new Error('That face is no longer available.');
      if (!face.template) {
        const views = [await embed(face.crop, false)];
        if (slots[slot].length <= 8) views.push(await embed(face.crop, true));
        face.template = core.pool(views);
      }
      return face.template;
    },

    /** One camera frame: most prominent face, whether it looks live, and its embedding. */
    async frame({ image, mirror }) {
      const faces = await detect(image, cameraScales());
      const main = core.mainFace(faces, image.width, image.height);
      if (main < 0) return { count: 0 };
      const { box, landmarks, score } = faces[main];
      const crop = core.alignForRecognition(image, landmarks);
      const wide = core.alignForLiveness(image, landmarks);
      if (!crop || !wide) return { count: 0 };
      const live = wide.outside > 0.3 ? null : (await run(liveness, core.toPlanar(wide, 0, 255, false), [1, 3, 80, 80]))[0][0];
      return {
        count: faces.length, box, landmarks, score, live,
        quality: core.assess(faces[main], crop),
        embedding: await embed(crop, mirror),
      };
    },
  };

  let queue = Promise.resolve();
  self.onmessage = ({ data }) => {
    if (data.type === 'asset') {
      (packed[data.name] = packed[data.name] || [])[data.part] = decode(data.base64);
      return;
    }
    // One job at a time: the runtime does not support overlapping runs.
    queue = queue.then(async () => {
      try {
        self.postMessage({ id: data.id, value: await handlers[data.type](data) });
      } catch (e) {
        self.postMessage({ id: data.id, error: String(e && e.message || e) });
      }
    });
  };
}

class FaceEngine {
  constructor() {
    this.pending = new Map();
    this.nextId = 1;
  }

  spawn() {
    const source = `(${FaceWorkerMain})((${FaceCoreFactory})());`;
    this.worker = new Worker(URL.createObjectURL(new Blob([source], { type: 'text/javascript' })));
    this.worker.onmessage = ({ data }) => {
      const p = this.pending.get(data.id);
      this.pending.delete(data.id);
      if (data.error !== undefined) p.reject(new Error(data.error)); else p.resolve(data.value);
    };
    this.worker.onerror = (e) => {
      const error = new Error(e.message || 'The recognition engine stopped unexpectedly.');
      for (const p of this.pending.values()) p.reject(error);
      this.pending.clear();
    };
  }

  call(type, payload, transfer) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type, id, ...payload }, transfer || []);
    });
  }

  static async hasGpu() {
    try {
      const adapter = navigator.gpu && await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      return !!adapter && !(adapter.info && adapter.info.isFallbackAdapter);
    } catch { return false; }
  }

  /** Start on the GPU when there is a working one, otherwise on the CPU. Returns 'gpu' or 'cpu'. */
  async start(prefer, onProgress) {
    const targets = prefer ? [prefer] : (await FaceEngine.hasGpu()) ? ['gpu', 'cpu'] : ['cpu'];
    for (const target of targets) {
      this.spawn();
      try {
        await FaceAssets.loadAll(
          target,
          (name, part, base64) => this.worker.postMessage({ type: 'asset', name, part, base64 }),
          onProgress,
        );
        await this.call('start', { target, expected: FaceAssets.selfTest });
        return target;
      } catch (e) {
        this.worker.terminate();
        if (target === targets[targets.length - 1]) throw e;
        console.warn('GPU not usable, falling back to the CPU:', e.message);
      }
    }
  }

  photo(slot, image) { return this.call('photo', { slot, image }, [image.data.buffer]); }
  template(slot, index) { return this.call('template', { slot, index }); }
  frame(image, mirror) { return this.call('frame', { image, mirror }, [image.data.buffer]); }
}
