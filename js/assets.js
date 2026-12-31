/*
 * Loads the packed binaries in assets/ through <script> tags, the only way a
 * page opened from disk may read its neighbours. Each part is handed on as soon
 * as it arrives so that the page never holds everything at once.
 */
const FaceAssets = {
  manifest: null,
  selfTest: null,
  sink: null,
  add(name, part, base64) { this.sink(name, part, base64); },

  script(file) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = 'assets/' + file;
      s.onload = () => { s.remove(); resolve(); };
      s.onerror = () => {
        s.remove();
        reject(new Error(`Could not load assets/${file}. Make sure the whole folder was copied, including "assets".`));
      };
      document.head.append(s);
    });
  },

  /** Load the shared models plus the runtime for `target` ('cpu' or 'gpu'). */
  async loadAll(target, sink, onProgress) {
    this.sink = sink;
    await this.script('manifest.js');
    await this.script('selftest.js');
    const entries = Object.entries(this.manifest)
      .filter(([name]) => name.startsWith(target + '-') || name.endsWith('.onnx'));
    const total = entries.reduce((n, [, m]) => n + m.parts, 0);
    let done = 0;
    for (const [name, m] of entries) {
      for (let i = 0; i < m.parts; i++) {
        await this.script(`${name}.${i}.js`);
        onProgress(++done / total);
      }
    }
  },
};
