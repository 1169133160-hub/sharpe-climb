// Estimate pressure from changes within each pool and from how narrow a
// candle is relative to its neighbours and its own history. Both filters
// use the completed hour. A depth reset between bars is not an inflow.
import { settle } from './descent.js';
import { SYMBOLS } from './universe.js';

const { abs, exp, log, max, min, sqrt, tanh, trunc } = Math;
const M = SYMBOLS.length;
const GRID = 1e6;
const PACE = 0.095;
const RESERVE = 1.25;
const RISK = 195;
const HOLD = 9;
const vector = () => new Float64Array(M);
const clip = (x, limit) => max(-limit, min(x, limit));

function logWidth(bar) {
  const range = log(bar.h / bar.l), body = log(bar.c / bar.o);
  return 0.5 * log(max(2e-7, 0.5 * range * range - 0.386 * body * body));
}

function createPressure() {
  const normal = vector(), quiet = vector(), inflow = vector();
  let count = 0;
  return bars => {
    const relative = bars.map((bar, i) => logWidth(bar) - normal[i]);
    const sorted = relative.slice().sort((x, y) => x - y);
    const common = (sorted[M / 2 - 1] + sorted[M / 2]) / 2;
    count++;
    for (let i = 0; i < M; i++) {
      const offset = clip(relative[i] - common, 1);
      const flow = log(bars[i].c_depth[0] / bars[i].o_depth[0]);
      normal[i] += offset / count;
      // Six-hour smoothers. Scale each input before combining the two.
      quiet[i] += (-offset / 0.27 - quiet[i]) / 6;
      inflow[i] += (clip(flow / 0.009, 4) - inflow[i]) / 6;
    }
    return { quiet, inflow };
  };
}

// Depth adjusts the return forecast. Use relative width only to revise
// risk, since the reference already uses candle widths in its drift.
function update(problem, { tide, own, currents, costs, pred }, { quiet, inflow }) {
  const { book, Q, a, trade } = problem;
  const factor = 0.92 * pred.mktP;
  for (let i = 0; i < M; i++) {
    const variance = 0.5 * (tide.own[i] + own.own[i]);
    const market = factor * pred.beta[i] * pred.beta[i];
    const noise = 1.32 * pred.varP[i] + 0.15 * market;
    const arithmetic = pred.mu[i] + 0.5 * (market + noise);
    const slow = 0.33 * tide.drift[i] + 0.05 * own.drift[i];
    const ensemble = slow + 0.19 * own.nextDrift[i] + 0.61 * currents.drift[i];
    a[i] = 0.35 * ensemble + 0.65 * arithmetic + 0.01 * sqrt(variance) * inflow[i];
    trade[i] = costs[i] / HOLD * (1 + 0.22 * tanh(M * abs(book[i]) - 0.5));
    for (let j = 0; j < M; j++) {
      Q[i * M + j] = RISK * 0.65 * factor * pred.beta[i] * pred.beta[j];
    }
    Q[i * M + i] += RISK * noise * exp(clip(-0.18 * quiet[i], 0.85));
  }
}

// Keep a separate target portfolio. Charge its trades against its own
// inventory even when only part of that trade reaches the final answer.
export function createPulse() {
  const observe = createPressure();
  const book = vector();
  const problem = { Q: new Float64Array(M * M), a: vector(), trade: vector(), held: null, book };
  let hours = 0, spent = 0;

  function blend(target) {
    const distance = target.reduce((s, x, i) => s + abs(x - book[i]), 0);
    const fraction = 0.30 * ((hours + 60) * PACE / (spent + 60 * PACE)) ** 0.65;
    const room = max(0, PACE * (hours + 1) + RESERVE - spent);
    const step = min(0.42, fraction, room / max(1e-8, distance));
    const result = {};
    for (let i = 0; i < M; i++) {
      const units = trunc(GRID * (book[i] + step * (target[i] - book[i])));
      spent += abs(units / GRID - book[i]);
      if (units) result[SYMBOLS[i]] = units / GRID;
    }
    hours++;
    return result;
  }

  return (bars, answer, readings) => {
    const pressure = observe(bars);
    if (!readings.own) return answer;
    for (let i = 0; i < M; i++) book[i] = answer[SYMBOLS[i]] || 0;
    update(problem, readings, pressure);
    const pace = (spent + 70 * PACE) / ((hours + 70) * PACE);
    problem.held ??= book.slice();
    const next = settle(problem.held.slice(), problem, 0.00012 * pace * pace);
    if (!next.every(Number.isFinite)) return answer;
    problem.held = next;
    return blend(next);
  };
}
