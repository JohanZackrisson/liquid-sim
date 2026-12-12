// A standing interfacial wave must oscillate at the period of linear two-layer theory.
// Theory is inviscid; viscosity makes the wave slightly slower and makes it decay.
import { describe, expect, it } from 'vitest';
import { interfacialOmega } from '../../src/sim';
import { engines, field } from './engines';

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('oscillates at the theoretical period and decays', async () => {
    const sim = await make({ L: 0.4, H: 0.2, nx: 64, initWaveAmp: 0.003, initWaveMode: 1 });
    // interface height at the left wall, from the amount of water in the first column
    const leftHeight = async () => {
      const F = await field(sim, 'F');
      let s = 0;
      for (let j = 0; j < sim.ny; j++) s += F[j * sim.nx];
      return s * sim.h - sim.Hs / 2;
    };
    const record: [number, number][] = [];
    while (sim.time < 8) {
      await sim.computeStats();          // keeps the CFL limit up to date
      sim.advance(0.02);
      record.push([sim.time, await leftHeight()]);
    }
    const zeros: number[] = [];
    for (let k = 1; k < record.length; k++) {
      const [ta, a] = record[k - 1], [tb, b] = record[k];
      if ((a > 0 && b <= 0) || (a < 0 && b >= 0)) zeros.push(ta + (tb - ta) * a / (a - b));
    }
    const period = 2 * (zeros[zeros.length - 1] - zeros[0]) / (zeros.length - 1);
    const theory = 2 * Math.PI / interfacialOmega(Math.PI / 0.4, { rho1: 998, rho2: 850, h1: sim.Hs / 2, h2: sim.Hs / 2, sigma: 0.05, g: 9.81 });
    expect(zeros.length).toBeGreaterThanOrEqual(4);
    expect(period / theory - 1).toBeGreaterThan(0);       // viscosity slows the wave ...
    expect(period / theory - 1).toBeLessThan(0.03);       // ... by 2% at this resolution

    const firstPeak = Math.max(...record.filter(([t]) => t < theory / 2 + 0.3).map(([, y]) => Math.abs(y)));
    const lastPeak = Math.max(...record.filter(([t]) => t > 8 - theory / 2).map(([, y]) => Math.abs(y)));
    expect(lastPeak).toBeLessThan(firstPeak);             // and decays
    expect(lastPeak).toBeGreaterThan(0.3 * firstPeak);    // but slowly
  });
});
