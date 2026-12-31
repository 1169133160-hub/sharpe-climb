// A large residual that is followed by excess volatility has more evidence
// of being a shock. The variance recursion carries part of its square into
// later bars. Use those bars only once they too have closed.
import { SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const { abs, min, sqrt, exp, tanh } = Math;
const vector = () => new Float64Array(M);
const KEEP = 0.877;
const SHOCK = 0.07;
const PRIOR_HOURS = 280;

function marketAt({ beta, r, mv, iv }, t) {
  let amount = 0, precision = 1 / mv[t];
  for (let i = 0; i < M; i++) {
    const j = t * M + i, weight = beta[i] / iv[j];
    amount += weight * r[j];
    precision += weight * beta[i];
  }
  return { move: amount / precision, precision };
}

function evidence({ n, r, v, stress, beta, own, mv, iv, shape, hod, lift, stressed, ok }) {
  const ranges = vector(), shocks = vector(), rangeScore = vector(), shockScore = vector();
  for (let t = n - 1; t >= 0; t--) {
    if (!ok[t]) continue;
    const { move, precision } = marketAt({ beta, r, mv, iv }, t);
    const level = shape[hod[t]] * (stress[t] ? stressed ** 2 : lift[t]);
    const age = exp(-0.0005 * (n - 1 - t));
    for (let i = 0; i < M; i++) {
      const j = t * M + i, b = beta[i], variance = iv[j], total = variance + mv[t] * b * b;
      const residual = r[j] - b * move;
      const score = own[i] * (stress[t] ? 0.2 : 1) * age / variance * residual;
      rangeScore[i] -= score * ranges[i] * SHOCK;
      shockScore[i] -= score * shocks[i] * SHOCK;

      // Update after scoring, so this hour cannot be its own confirmation.
      // Adjust bar width for a large close-to-close move and bound outliers.
      const x = r[j] ** 2 / total, y = residual ** 2 / variance;
      const width = v[j] / total / (1 - 0.132 * x / (1 + 0.16 * x));
      const excess = (min(5, width) - 1) * (variance / total);
      const surprise = 9 * y / (8 + y) - 1 + b * b / precision / variance;
      const scale = level * own[i] / variance;
      ranges[i] = KEEP * ranges[i] + scale * excess;
      shocks[i] = KEEP * shocks[i] + scale * surprise;
    }
  }
  return rangeScore.map((x, i) => 2 * (x / (n + PRIOR_HOURS)) + 0.5 * (shockScore[i] / (n + PRIOR_HOURS)));
}

// Shrink the book if the new evidence contradicts the relative drift,
// particularly when the reference already carries substantial risk.
function sizing({ mu, beta, idio }, reference, correction, forecast) {
  let loading = 0, precision = 0, risk = 0, gross = 0;
  for (let i = 0; i < M; i++) {
    loading += mu[i] * beta[i] / idio[i];
    precision += beta[i] ** 2 / idio[i];
    risk += reference[i] ** 2 * idio[i];
    gross += abs(reference[i]);
  }
  let strength = 0, agreement = 0;
  for (let i = 0; i < M; i++) {
    const relative = mu[i] - beta[i] * loading / precision;
    forecast[i] = relative + correction[i];
    strength += relative ** 2 / idio[i];
    agreement += correction[i] * relative / idio[i];
  }
  const z = sqrt(8760 * strength);
  const capacity = z / 8 + 0.55 - 0.5 * (gross / 0.6 + sqrt(8760 * risk) / 0.14);
  return 0.23 * tanh(capacity + 0.3 * (agreement * 8760 / (z + 0.1)));
}

export function createShockSignal() {
  const correction = vector(), forecast = vector();
  let first = true, scale = 0;
  return (vol, view, reference) => {
    const reading = evidence(vol);
    for (let i = 0; i < M; i++) {
      correction[i] = first ? reading[i] : 0.5 * reading[i] + 0.5 * correction[i];
    }
    const target = sizing(view, reference, correction, forecast);
    scale = first ? target : 0.75 * scale + 0.25 * target;
    first = false;
    return { correction, forecast, multiplier: 1 + scale };
  };
}

// A new position must earn its spread before the directional estimate fades.
// Combine risk-adjusted drift and expected cost coverage over 65 hours.
// The current variance may include a temporary shock, so reduce the penalty
// for elevated risk when the variance filters predict mean reversion.
export function tradeBands({ hm, hi }, { idio }, forecast, held, costs, hold) {
  return costs.map((cost, i) => {
    const edge = abs(forecast[i]);
    const strength = edge * sqrt(8760 / idio[i]);
    const coverage = edge * 65 / cost;
    const transient = 0.8 * Math.log(hm) + 0.15 * Math.log(hi[i]);
    const score = 0.8 * strength + 0.4 * coverage + transient;
    const inventory = min(1, M * abs(held[i]));
    // Fade the entry test out as the position reaches an equal-weight share.
    const entry = exp(-0.55 * (1 - inventory) * tanh(0.8 * (score - 1.85)));
    return (cost / hold) * (1 + 0.46 * inventory) * entry;
  });
}
