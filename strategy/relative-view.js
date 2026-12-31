// Compare recent relative returns with the slower drift forecast. Use the agreement
// for sizing and for the cost of changing a position, without chasing the last bar.
import { SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const { abs, exp, min, sign, sqrt, tanh } = Math;
const MEMORY = 12; // hours, one normal decision interval
const DECAY = exp(-1 / MEMORY);
const YEAR = 8760;
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

// Remove the beta-weighted market move in inverse variance units. The bounded
// Student score limits the influence of a single jump on the whole next interval.
function recentScores({ beta, own, n, r, ok }) {
  const score = new Float64Array(M);
  const weights = beta.map((b, i) => b / own[i]);
  const precision = dot(beta, weights);
  for (let t = Math.max(0, n - 10 * MEMORY); t < n; t++) {
    const row = t * M;
    let factor = 0;
    for (let i = 0; i < M; i++) factor += weights[i] * r[row + i];
    factor /= precision;
    for (let i = 0; i < M; i++) {
      const z = (r[row + i] - beta[i] * factor) / sqrt(own[i]);
      // A filled bar makes the factor estimate less reliable for all legs.
      const reliability = ok[t] ? 1 : 0.5;
      score[i] = DECAY * score[i] + reliability * 9 * z / (8 + z * z);
    }
  }
  return score.map(x => x / sqrt(MEMORY));
}

export function relativeView(vol, view, reference, held, elapsed) {
  const { beta, idio, market, mu } = view;
  const score = recentScores(vol);
  const axis = beta.map((b, i) => b / sqrt(idio[i]));
  const neutral = values => {
    const scaled = values.map((x, i) => x * sqrt(YEAR / idio[i]));
    const slope = dot(scaled, axis) / dot(axis, axis);
    return scaled.map((x, i) => x - slope * axis[i]);
  };
  const drift = neutral(mu.map((x, i) => x - 0.5 * (idio[i] + beta[i] ** 2 * market)));
  const simple = neutral(mu);
  const alignment = dot(score, drift) / (0.2 + sqrt(dot(drift, drift)));
  const strength = sqrt(dot(simple, simple)) / M;

  // Allow less extra exposure when the other sleeves already carry substantial risk.
  const gross = reference.reduce((s, x) => s + abs(x), 0);
  const risk = sqrt(YEAR * reference.reduce((s, x, i) => s + x * x * idio[i], 0)) / 0.14;
  const tilt = 0.27 * tanh(0.25 * alignment + 0.43 * strength + 0.48 - 0.42 * risk - 0.87 * gross);

  // Lean on the reference early. As evidence accumulates, give more weight
  // to the fitted drift, especially if the reference already takes substantial risk.
  const anchor = 0.55 + 0.3 * tanh(2.1 - risk - elapsed / 180);

  // Hold confirmed positions through small revisions. When recent returns turn
  // against us, the buffer falls back toward the actual execution cost.
  const band = held.map((x, i) => 1 + min(1, M * abs(x)) * (0.55 + 0.32 * tanh(sign(x) * score[i])));
  return { tilt, band, anchor };
}
