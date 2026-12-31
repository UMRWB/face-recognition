/*
 * Loads the packed binaries in assets/ through <script> tags, the only way a
 * page opened from disk may read its neighbours. Each part is handed on as soon
 * as it arrives so that the page never holds everything at once.
 */
const FaceAssets = {
  manifest: null,
  selfTest: null,
  sink: null,
  add(name, part, length, text) { this.sink({ name, part, length, text }); },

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

  async loadAll(sink, onProgress) {
    this.sink = sink;
    await Promise.all([this.script('manifest.js'), this.script('selftest.js')]);
    const files = Object.entries(this.manifest).flatMap(([name, { parts }]) => Array.from({ length: parts }, (_, i) => `${name}.${i}.js`));
    let done = 0;
    await Promise.all(files.map((f) => this.script(f).then(() => onProgress(++done / files.length))));
  },
};
