// Forced sloshing in the default tank, saving a picture of the interface every SNAP seconds
// to experiments/out/. ARGS: ROLL (degrees, default 2), SWAY (m, default 0), PERIOD (s, default 6.6),
// NX (default 256), T (default 20), SNAP (default 4).
const sim = await make({ nx: ARGS.NX || 256, rollAmp: ARGS.ROLL ?? 2, swayAmp: ARGS.SWAY || 0, period: ARGS.PERIOD || 6.6 });
const images = {}, log = [];
let next = 0;
while (sim.time < (ARGS.T || 20)) {
  await sim.computeStats();
  sim.advance(0.05, 200);
  if (sim.time >= next - 1e-9) {
    images['slosh_t' + String(Math.round(sim.time)).padStart(3, '0')] = await snapshot(sim);
    const s = sim.stats;
    log.push({ t: +sim.time.toFixed(1), maxSpeed: +s.umax.toFixed(3), waterVolumeDrift: (s.vol1 - s.vol0) / s.vol0 });
    next += ARGS.SNAP || 4;
  }
}
return { grid: sim.nx + 'x' + sim.ny, steps: sim.steps, log, images };
