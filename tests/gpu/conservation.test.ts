// Volume of fluid: each liquid's volume must be conserved and the fraction must stay in [0, 1],
// even when the interface breaks up.
import { describe, expect, it } from 'vitest';
import { engines } from './engines';

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('conserves each liquid and keeps F within [0, 1] under violent forcing', async () => {
    // a small tank rolled hard near its resonance: the interface overturns within a few seconds
    const sim = await make({ L: 0.5, H: 0.125, nx: 128, rollAmp: 8, period: 3.2 });
    const cells = sim.nx * sim.ny;
    let worstOver = 0;
    while (sim.time < 4) {
      sim.advance(0.25, 400);
      const s = await sim.computeStats();
      worstOver = Math.max(worstOver, s.over);
      expect(Math.abs(s.vol1 - s.vol0) / s.vol0).toBeLessThan(1e-5);                       // water
      expect(Math.abs((cells - s.vol1) - (cells - s.vol0)) / (cells - s.vol0)).toBeLessThan(1e-5);   // oil
    }
    expect(worstOver).toBeLessThan(1e-5);
    expect((await sim.computeStats()).umax).toBeGreaterThan(0.02);   // it really did move
  });
});
