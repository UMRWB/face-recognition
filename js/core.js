/*
 * Pure image maths for the face pipeline: no DOM, no network, no model runtime.
 *
 * It is written as a factory so that the same source can be used by the page,
 * injected into a Web Worker (file:// pages cannot load worker files) and
 * required from Node by the benchmark in tools/.
 *
 * Images are { data: Uint8ClampedArray RGBA, width, height }, i.e. ImageData.
 */
function FaceCoreFactory() {
  'use strict';

  // Where eyes, nose and mouth corners must land in the 112x112 recogniser input.
  const ARCFACE_TEMPLATE = [
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
  ];
  // Same, for the 80x80 liveness input (shows more of the surroundings).
  const LIVENESS_TEMPLATE = [
    [32.03, 38.06], [47.89, 37.98], [40.01, 47.08], [33.5, 56.36], [46.63, 56.29],
  ];
  const STRIDES = [8, 16, 32];

  /** Least-squares similarity transform mapping src points onto dst points. */
  function similarity(src, dst) {
    const n = src.length;
    let sx = 0, sy = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) {
      sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1];
    }
    sx /= n; sy /= n; dx /= n; dy /= n;
    let re = 0, im = 0, norm = 0;
    for (let i = 0; i < n; i++) {
      const ax = src[i][0] - sx, ay = src[i][1] - sy;
      const bx = dst[i][0] - dx, by = dst[i][1] - dy;
      re += ax * bx + ay * by;
      im += ax * by - ay * bx;
      norm += ax * ax + ay * ay;
    }
    if (!(norm > 0)) return null;
    const a = re / norm, b = im / norm;
    if (!(a * a + b * b > 0)) return null;
    return { a, b, tx: dx - (a * sx - b * sy), ty: dy - (b * sx + a * sy) };
  }

  /**
   * Resample img through a similarity transform into a size x size RGB float
   * array (0..255, interleaved). Shrinking is anti-aliased by averaging several
   * samples per output pixel. `outside` is the share of the crop that fell
   * outside the source; those pixels are black, or edge-replicated on request.
   */
  function warp(img, m, size, replicate) {
    const { data, width: w, height: h } = img;
    const out = new Float32Array(size * size * 3);
    const det = m.a * m.a + m.b * m.b;
    const ia = m.a / det, ib = m.b / det;
    const n = Math.max(1, Math.min(8, Math.round(1 / Math.sqrt(det))));
    const share = 1 / (n * n);
    let outside = 0;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        let r = 0, g = 0, b = 0;
        for (let j = 0; j < n; j++) {
          for (let i = 0; i < n; i++) {
            const ux = x + (i + 0.5) / n - 0.5 - m.tx;
            const uy = y + (j + 0.5) / n - 0.5 - m.ty;
            let px = ia * ux + ib * uy;
            let py = -ib * ux + ia * uy;
            if (px < 0 || py < 0 || px > w - 1 || py > h - 1) {
              outside += share;
              if (!replicate) continue;
              px = Math.min(Math.max(px, 0), w - 1);
              py = Math.min(Math.max(py, 0), h - 1);
            }
            const x0 = px | 0, y0 = py | 0;
            const x1 = x0 + 1 < w ? x0 + 1 : x0, y1 = y0 + 1 < h ? y0 + 1 : y0;
            const fx = px - x0, fy = py - y0;
            const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
            const p00 = (y0 * w + x0) * 4, p10 = (y0 * w + x1) * 4;
            const p01 = (y1 * w + x0) * 4, p11 = (y1 * w + x1) * 4;
            r += data[p00] * w00 + data[p10] * w10 + data[p01] * w01 + data[p11] * w11;
            g += data[p00 + 1] * w00 + data[p10 + 1] * w10 + data[p01 + 1] * w01 + data[p11 + 1] * w11;
            b += data[p00 + 2] * w00 + data[p10 + 2] * w10 + data[p01 + 2] * w01 + data[p11 + 2] * w11;
          }
        }
        const o = (y * size + x) * 3;
        out[o] = r * share; out[o + 1] = g * share; out[o + 2] = b * share;
      }
    }
    return { rgb: out, size, outside: outside / (size * size) };
  }

  /** Resize to w x h, keeping the proportions; anti-aliased. */
  function resample(img, w, h) {
    const data = new Uint8ClampedArray(w * h * 4);
    const size = Math.max(w, h);
    const { rgb } = warp(img, { a: w / img.width, b: 0, tx: 0.5 * w / img.width - 0.5, ty: 0.5 * w / img.width - 0.5 }, size, true);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const s = (y * size + x) * 3, d = (y * w + x) * 4;
        data[d] = rgb[s]; data[d + 1] = rgb[s + 1]; data[d + 2] = rgb[s + 2]; data[d + 3] = 255;
      }
    }
    return { data, width: w, height: h };
  }

  /** Interleaved RGB -> planar tensor data, (v - mean) / std, optionally mirrored. */
  function toPlanar(crop, mean, std, mirror) {
    const { rgb, size } = crop;
    const plane = size * size;
    const out = new Float32Array(plane * 3);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const s = (y * size + (mirror ? size - 1 - x : x)) * 3;
        const d = y * size + x;
        out[d] = (rgb[s] - mean) / std;
        out[d + plane] = (rgb[s + 1] - mean) / std;
        out[d + 2 * plane] = (rgb[s + 2] - mean) / std;
      }
    }
    return out;
  }

  /**
   * Fit the image into the centre of a canvas x canvas detector input with its
   * long side scaled to `content` pixels. Returns the tensor data and mapping.
   */
  function letterbox(img, canvas, content) {
    const { data, width: w, height: h } = img;
    const scale = content / Math.max(w, h);
    const ox = Math.round((canvas - w * scale) / 2), oy = Math.round((canvas - h * scale) / 2);
    const m = { a: scale, b: 0, tx: ox + 0.5 * scale - 0.5, ty: oy + 0.5 * scale - 0.5 };
    if (scale >= 1) return { tensor: toPlanar(warp(img, m, canvas, false), 127.5, 128, false), canvas, m };

    // Shrinking: every source pixel is added once to the one or two output
    // columns and rows it covers, weighted by overlap.
    const cols = Math.max(1, Math.round(w * scale)), rows = Math.max(1, Math.round(h * scale));
    const left = new Int32Array(w), leftShare = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      const start = x * scale, column = Math.min(cols - 1, Math.floor(start));
      left[x] = column;
      leftShare[x] = column === cols - 1 ? scale : Math.min(scale, column + 1 - start);
    }
    const sums = new Float32Array(cols * rows * 3), weights = new Float32Array(cols * rows);
    const line = new Float32Array((cols + 1) * 3), lineWeight = new Float32Array(cols + 1);
    for (let y = 0; y < h; y++) {
      line.fill(0);
      lineWeight.fill(0);
      for (let x = 0, p = y * w * 4; x < w; x++, p += 4) {
        const c = left[x], k = leftShare[x], rest = scale - k;
        const r = data[p], g = data[p + 1], b = data[p + 2];
        line[c * 3] += r * k; line[c * 3 + 1] += g * k; line[c * 3 + 2] += b * k;
        lineWeight[c] += k;
        if (rest > 0) {
          line[c * 3 + 3] += r * rest; line[c * 3 + 4] += g * rest; line[c * 3 + 5] += b * rest;
          lineWeight[c + 1] += rest;
        }
      }
      const start = y * scale, row = Math.min(rows - 1, Math.floor(start));
      const above = row === rows - 1 ? scale : Math.min(scale, row + 1 - start);
      for (const [r, k] of [[row, above], [row + 1, scale - above]]) {
        if (k <= 0 || r >= rows) continue;
        const at = r * cols;
        for (let i = 0; i < cols * 3; i++) sums[at * 3 + i] += line[i] * k;
        for (let i = 0; i < cols; i++) weights[at + i] += lineWeight[i] * k;
      }
    }
    const plane = canvas * canvas;
    const tensor = new Float32Array(plane * 3).fill(-127.5 / 128);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const from = y * cols + x, to = (y + oy) * canvas + x + ox, k = 1 / weights[from];
        tensor[to] = (sums[from * 3] * k - 127.5) / 128;
        tensor[to + plane] = (sums[from * 3 + 1] * k - 127.5) / 128;
        tensor[to + 2 * plane] = (sums[from * 3 + 2] * k - 127.5) / 128;
      }
    }
    return { tensor, canvas, m };
  }

  /** Decode the nine SCRFD outputs (3 score, 3 box, 3 landmark maps). */
  function decodeDetections(outputs, box, minScore) {
    const { canvas, m } = box;
    const back = (x, y) => [(x - m.tx) / m.a, (y - m.ty) / m.a];
    const faces = [];
    STRIDES.forEach((stride, level) => {
      const scores = outputs[level], boxes = outputs[level + 3], points = outputs[level + 6];
      const cols = canvas / stride;
      for (let i = 0; i < scores.length; i++) {
        if (scores[i] < minScore) continue;
        const cell = i >> 1; // two anchors per cell
        const cx = (cell % cols) * stride, cy = Math.floor(cell / cols) * stride;
        const [x1, y1] = back(cx - boxes[i * 4] * stride, cy - boxes[i * 4 + 1] * stride);
        const [x2, y2] = back(cx + boxes[i * 4 + 2] * stride, cy + boxes[i * 4 + 3] * stride);
        const landmarks = [];
        for (let k = 0; k < 5; k++) {
          landmarks.push(back(cx + points[i * 10 + k * 2] * stride, cy + points[i * 10 + k * 2 + 1] * stride));
        }
        faces.push({ box: [x1, y1, x2, y2], score: scores[i], landmarks });
      }
    });
    return faces;
  }

  function iou(a, b) {
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
    const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const inter = w * h;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  }

  function nms(faces, limit) {
    const kept = [];
    for (const f of faces.slice().sort((p, q) => q.score - p.score)) {
      if (kept.every((k) => iou(k.box, f.box) < limit)) kept.push(f);
    }
    return kept;
  }

  const area = (f) => (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);

  /** Index of the most prominent face: large, and near the centre of the frame. */
  function mainFace(faces, width, height) {
    let best = -1, bestValue = -Infinity;
    faces.forEach((f, i) => {
      const dx = (f.box[0] + f.box[2]) / 2 - width / 2, dy = (f.box[1] + f.box[3]) / 2 - height / 2;
      const value = area(f) - 2 * (dx * dx + dy * dy);
      if (value > bestValue) { bestValue = value; best = i; }
    });
    return best;
  }

  function normalise(v) {
    let s = 0;
    for (let i = 0; i < v.length; i++) s += v[i] * v[i];
    const n = Math.sqrt(s) || 1;
    return Float32Array.from(v, (x) => x / n);
  }

  /** Unit-length sum of vectors. */
  function pool(vectors) {
    const sum = new Float32Array(vectors[0].length);
    for (const v of vectors) for (let i = 0; i < sum.length; i++) sum[i] += v[i];
    return normalise(sum);
  }

  function cosine(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  const alignForRecognition = (img, landmarks) => {
    const m = similarity(landmarks, ARCFACE_TEMPLATE);
    return m && warp(img, m, 112, false);
  };
  const alignForLiveness = (img, landmarks) => {
    const m = similarity(landmarks, LIVENESS_TEMPLATE);
    return m && warp(img, m, 80, true);
  };

  /** Properties of the photo that make a comparison less trustworthy. */
  function assess(face, crop) {
    const [le, re, nose, lm, rm] = face.landmarks;
    const eye = Math.hypot(re[0] - le[0], re[1] - le[1]);
    // Sideways turn: nose offset from the mid-line, along the eye axis (0 = frontal).
    const ux = (re[0] - le[0]) / (eye || 1), uy = (re[1] - le[1]) / (eye || 1);
    const mx = (le[0] + re[0] + lm[0] + rm[0]) / 4, my = (le[1] + re[1] + lm[1] + rm[1]) / 4;
    const height = Math.hypot((lm[0] + rm[0] - le[0] - re[0]) / 2, (lm[1] + rm[1] - le[1] - re[1]) / 2);
    const turn = Math.abs((nose[0] - mx) * ux + (nose[1] - my) * uy) / (Math.max(eye, height) || 1);
    // Sharpness (variance of the Laplacian) and brightness of the aligned face.
    const { rgb, size } = crop;
    const g = new Float32Array(size * size);
    let bright = 0;
    for (let i = 0; i < g.length; i++) {
      g[i] = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2];
      bright += g[i];
    }
    let s = 0, s2 = 0, n = 0;
    for (let y = 24; y < size - 8; y++) {
      for (let x = 24; x < size - 24; x++) {
        const i = y * size + x;
        const l = g[i - 1] + g[i + 1] + g[i - size] + g[i + size] - 4 * g[i];
        s += l; s2 += l * l; n++;
      }
    }
    return {
      eyeDistance: eye, turn, brightness: bright / g.length,
      sharpness: s2 / n - (s / n) * (s / n), outside: crop.outside,
    };
  }

  return {
    similarity, warp, resample, toPlanar, letterbox, decodeDetections, iou, nms, mainFace, area,
    normalise, pool, cosine, alignForRecognition, alignForLiveness, assess,
  };
}

if (typeof module !== 'undefined') module.exports = FaceCoreFactory();
