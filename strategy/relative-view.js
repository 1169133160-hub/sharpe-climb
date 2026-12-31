// Estimate when it is worth paying to trade. All rates are per hour and all
// positions are fractions of the book. The only history is local to one path.
const { abs, cbrt, max, min, sqrt, tanh } = Math;
const YEAR = 8760;
const PRIOR_HOURS = 240;
const STRESS_COST = 3.6;
const dot = (x, y) => x.reduce((s, a, i) => s + a * y[i], 0);

// Project the expected returns off the market in units of residual volatility.
function strength({ mu, beta, idio }) {
  const scaled = mu.map((x, i) => x / sqrt(idio[i]));
  const axis = beta.map((b, i) => b / sqrt(idio[i]));
  const slope = dot(scaled, axis) / dot(axis, axis);
  const residual = scaled.map((x, i) => x - slope * axis[i]);
  return sqrt(YEAR * dot(residual, residual)) / mu.length;
}

// For a diffusing forecast, a band of width b takes about b^2 / variance
// hours to cross. Balancing the accumulated edge against the fee gives a
// cube-root boundary. The forecast becomes more stable as observations accrue.
function boundary(cost, ownVariance, hours, inventory, impliedEdge, stressed, left) {
  const uncertainty = 1.8 * sqrt(ownVariance) / (hours + PRIOR_HOURS);
  const hurdle = cbrt(1.5 * cost * uncertainty * uncertainty);
  const coverage = abs(impliedEdge) / hurdle;
  const support = 1 - 0.26 * tanh(coverage - 1);
  const friction = (0.74 + 0.57 * inventory) * (stressed ? STRESS_COST : 1);
  // Even a well-supported trade needs to earn its fee before the window ends.
  return max(cost / left, hurdle * support * friction);
}

export function createTradingRule() {
  let load, conviction;
  return function priceTrades(vol, view, reference, held, costs, implied, stressed, left, riskPrice) {
    const risk = sqrt(YEAR * reference.reduce((s, x, i) => s + x * x * view.idio[i], 0)) / 0.14;
    const gross = reference.reduce((s, x) => s + abs(x), 0);
    const pressure = tanh(1.35 * (risk - 0.9) + 4 * (vol.liftNow - 1) + 0.65 * (gross - 0.55));
    const opportunity = tanh(strength(view) - risk + 0.32);
    load = load === undefined ? pressure : 0.85 * load + 0.15 * pressure;
    conviction = conviction === undefined ? opportunity : 0.87 * conviction + 0.13 * opportunity;
    const k = costs.map((c, i) => boundary(
      c, vol.own[i], vol.n, min(1, held.length * abs(held[i])), riskPrice * implied[i], stressed, left,
    ));
    return { k, anchor: 32 - 26 * load, scale: 1 + 0.25 * conviction };
  };
}
