// Standing interfacial wave in a 0.4 × 0.2 m box, released from a 3 mm cosine.
// Compares the measured period with linear two-layer theory (physics.interfacialOmega).
// Theory is inviscid; viscosity makes the simulated period about 1-2% longer (3.169 s at NX=128
// against 3.120 s). With 1/10 of the real viscosities (add MU1=0.0001 MU2=0.003) the period
// converges to theory as the grid is refined: 64 → 3.175 s, 128 → 3.146 s, 256 → 3.136 s.
// ARGS: NX (cells along the box, default 128), T (simulated seconds, default 8), MU1, MU2.
const nx = ARGS.NX || 128, Tend = ARGS.T || 8;
const viscosity = {};
if (ARGS.MU1) viscosity.mu1 = ARGS.MU1;
if (ARGS.MU2) viscosity.mu2 = ARGS.MU2;
const sim = await make({ L: 0.4, H: 0.2, nx, initWaveAmp: 0.003, initWaveMode: 1, ...viscosity });
// interface height at the left wall, from the water column height
const leftHeight = async () => {
  const f = await sim.readField('F');
  let s = 0;
  for (let j = 0; j < sim.ny; j++) s += f.data[j * sim.nx];
  return s * sim.h - sim.Hs / 2;
};
const record = [];
const t0 = performance.now();
while (sim.time < Tend) {
  await sim.computeStats();
  sim.advance(0.02);
  record.push([sim.time, await leftHeight()]);
}
const stats = await sim.computeStats();
// period from the zero crossings
const zeros = [];
for (let i = 1; i < record.length; i++) {
  const [ta, a] = record[i - 1], [tb, b] = record[i];
  if ((a > 0 && b <= 0) || (a < 0 && b >= 0)) zeros.push(ta + (tb - ta) * a / (a - b));
}
const omega = LiquidSim.interfacialOmega(Math.PI / 0.4, { rho1: 998, rho2: 850, h1: sim.Hs / 2, h2: sim.Hs / 2, sigma: 0.05, g: 9.81 });
return {
  grid: sim.nx + 'x' + sim.ny, steps: sim.steps, wallSeconds: +((performance.now() - t0) / 1000).toFixed(1),
  periodTheory: +(2 * Math.PI / omega).toFixed(4),
  periodSimulated: +(2 * (zeros[zeros.length - 1] - zeros[0]) / (zeros.length - 1)).toFixed(4),
  waterVolumeDrift: (stats.vol1 - stats.vol0) / stats.vol0,
};
