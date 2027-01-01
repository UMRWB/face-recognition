/*
 * Turns a similarity score into a verdict. The numbers were measured with
 * tools/lfw-embed.js and tools/lfw-score.js; see "Accuracy" in README.md.
 */
const FaceDecision = {
  // Scores this far below the threshold are reported as unclear, not as different.
  margin: 0.1,
  liveThreshold: 0.8,
  defaultLevel: 'balanced',
  levels: {
    lenient: { label: 'Lenient: fewer missed matches', threshold: 0.25 },
    balanced: { label: 'Balanced', threshold: 0.32 },
    strict: { label: 'Strict: fewer false matches', threshold: 0.42 },
  },

  // [score, share of 29.6 million different-person LFW pairs scoring at least that].
  // It stops at 0.35: above that, the few remaining pairs are mostly one person
  // listed under two names, so the data cannot support a rarer claim.
  falseMatch: [[0.10, 5.26e-2], [0.15, 8.74e-3], [0.20, 1.19e-3], [0.25, 1.49e-4], [0.30, 1.93e-5], [0.35, 2.97e-6]],

  /**
   * `counts`: how many faces were considered on each side; the best pair gave the score.
   * `poor`, `unreadable`: for each of the two faces, whether it is hard or impossible to recognise.
   */
  judge(score, threshold, { counts = [1, 1], poor = [false, false], unreadable = [false, false], caution = '' } = {}) {
    const faces = Math.max(...counts), both = Math.min(...counts) > 1;
    const advice = 'Try a sharper, front-facing photo in even light.';
    if (unreadable.includes(true)) {
      return { kind: 'unsure', title: 'Can’t tell', detail: `${unreadable[0] && unreadable[1] ? 'Both faces are' : 'One of the faces is'} too unclear to recognise. ${advice}` };
    }
    // Two poor photos can resemble each other by accident, so they must match better.
    const needed = threshold + (poor[0] && poor[1] ? this.margin : 0);
    // And with a poor photo, a low score is weaker evidence that the people differ.
    const different = threshold - this.margin * (poor.includes(true) ? 2 : 1);
    if (score >= needed) {
      const text = faces === 1 ? 'The two faces match.' : both ? 'The most similar pair of faces matches.' : `The closest of ${faces} faces matches.`;
      return { kind: 'yes', title: 'Same person', detail: text + caution };
    }
    if (score >= different) {
      const why = score >= threshold ? 'They look alike, but both photos are too poor to be sure.' : 'Too close to call.';
      return { kind: 'unsure', title: 'Unclear', detail: `${why} ${advice}` };
    }
    if (faces > 1) return { kind: 'no', title: 'No match', detail: (both ? 'Nobody in one photo matches anyone in the other.' : `None of the ${faces} faces matches.`) + caution };
    return { kind: 'no', title: 'Different people', detail: `The two faces do not match.${caution}` };
  },

  /**
   * How often unrelated people score this high, in words. Taking the best of
   * several comparisons gives chance that many more tries, so the odds shrink.
   */
  rarity(score, comparisons = 1) {
    const odds = (rate) => 1 / (1 - (1 - rate) ** comparisons);
    const say = (often, n) => (comparisons > 1
      ? `With ${comparisons} comparisons to choose from, unrelated people reach this score ${often.toLowerCase()} 1 in ${this.round(n)} times.`
      : `${often} 1 in ${this.round(n)} pairs of unrelated people score this high.`);
    const table = this.falseMatch;
    if (score < table[0][0]) return 'A score this low is typical of different people.';
    const last = table[table.length - 1];
    if (score >= last[0]) return say('Fewer than', odds(last[1]));
    const i = table.findIndex(([s]) => s > score) - 1;
    const [s0, r0] = table[i], [s1, r1] = table[i + 1];
    const rate = Math.exp(Math.log(r0) + (Math.log(r1) - Math.log(r0)) * (score - s0) / (s1 - s0));
    if (odds(rate) < 2) return 'With this many faces to choose from, unrelated people often score this high.';
    return say('About', odds(rate));
  },

  round(n) {
    const p = 10 ** Math.floor(Math.log10(n));
    return (Math.round(n / p) * p).toLocaleString('en');
  },

  /** Reasons to distrust a face, in words. See assess() in js/core.js. */
  problems(q) {
    const out = [];
    if (q.small) out.push('very small');
    if (q.blurry) out.push('blurry');
    if (q.glare) out.push('too bright');
    if (q.flat) out.push(q.brightness < 60 ? 'too dark' : 'washed out');
    if (q.turn > 0.33) out.push('turned to the side');
    if (q.outside > 0.12) out.push('partly outside the picture');
    return out;
  },
};
