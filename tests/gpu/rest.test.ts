// A tank at rest with a level interface is in hydrostatic balance and must stay still.
import { describe, expect, it } from 'vitest';
import { engines, field, maxAbs } from './engines';

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('keeps a level interface at rest', async () => {
    const sim = await make({ L: 0.5, H: 0.125, nx: 64 });
    const F0 = (await field(sim, 'F')).slice();
    for (let k = 0; k < 200; k++) sim.step(0.005);
    expect((await sim.computeStats()).umax).toBeLessThan(1e-6);
    const F = await field(sim, 'F');
    for (let i = 0; i < F.length; i++) expect(F[i]).toBeCloseTo(F0[i], 5);   // only float rounding
  });

  it.skipIf(!available)('builds the hydrostatic pressure jump across the interface', async () => {
    // reduced-gravity form: the pressure gradient in each layer is (ρ - ρ0) g with ρ0 the mean
    const sim = await make({ L: 0.5, H: 0.125, nx: 64 });
    for (let k = 0; k < 20; k++) sim.step(0.005);
    const P = await field(sim, 'P'), n = sim.nx, i = n / 2;
    const dPdy = (j: number) => (P[(j + 1) * n + i] - P[j * n + i]) / sim.h;
    const rho0 = (998 + 850) / 2;
    expect(dPdy(3)).toBeCloseTo(-(998 - rho0) * 9.81, 1);                // in the water
    expect(dPdy(sim.ny - 4)).toBeCloseTo(-(850 - rho0) * 9.81, 1);       // in the oil
    expect(maxAbs(await field(sim, 'U'))).toBeLessThan(1e-6);
  });
});
