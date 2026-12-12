// A circular water drop at rest in oil without gravity: the pressure jump must equal σ/R
// (Laplace) and the spurious currents that surface-tension schemes create must die away.
import { describe, expect, it } from 'vitest';
import { engines, field } from './engines';

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('gives the Laplace pressure jump with vanishing spurious currents', async () => {
    const R = 0.02, sigma = 0.05;
    const sim = await make({ L: 0.1, H: 0.1, nx: 64, g: 0, init: 'drop', dropR: R, sigma, mu1: 0.01, mu2: 0.01 });
    sim.advance(1.0, 2000);
    const P = await field(sim, 'P'), n = sim.nx;
    const inside = P[(n / 2) * n + n / 2], outside = P[2 * n + 2];
    expect((inside - outside) / (sigma / R)).toBeCloseTo(1, 1.5);    // within ~1.5%
    expect((await sim.computeStats()).umax).toBeLessThan(5e-5);     // m/s
  });
});
