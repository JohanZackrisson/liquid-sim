// Behaviour of the Solver interface that the page relies on.
import { describe, expect, it } from 'vitest';
import { engines, field } from './engines';

describe.each(engines)('$name', ({ make, available }) => {
  it.skipIf(!available)('reset() returns to the initial state and can change the grid', async () => {
    const sim = await make({ L: 0.5, H: 0.125, nx: 64, initTilt: 5 });
    const F0 = (await field(sim, 'F')).slice();
    sim.advance(0.5, 200);
    expect(sim.time).toBeCloseTo(0.5, 9);
    sim.reset();
    expect(sim.time).toBe(0);
    expect(sim.steps).toBe(0);
    expect(Array.from(await field(sim, 'F'))).toEqual(Array.from(F0));
    expect((await sim.computeStats()).umax).toBe(0);

    sim.reset({ nx: 128 });
    expect([sim.nx, sim.ny]).toEqual([128, 32]);
    expect((await field(sim, 'F')).length).toBe(128 * 32);
  });

  it.skipIf(!available)('applies parameter changes between steps', async () => {
    const sim = await make({ L: 0.5, H: 0.125, nx: 64 });
    sim.advance(0.3, 200);
    expect((await sim.computeStats()).umax).toBeLessThan(1e-4);   // at rest, up to float rounding
    sim.p.rollAmp = 5; sim.p.period = 2;                             // start rocking
    sim.advance(0.3, 200);
    expect((await sim.computeStats()).umax).toBeGreaterThan(1e-3);
  });

  it.skipIf(!available)('limits the time step by the flow speed', async () => {
    const sim = await make({ L: 0.5, H: 0.125, nx: 64, initTilt: 20 });
    const before = sim.maxStableDt();
    sim.advance(0.4, 400);
    await sim.computeStats();
    expect(sim.maxStableDt()).toBeLessThan(before);
    expect(sim.maxStableDt()).toBeLessThanOrEqual(sim.p.cfl * sim.h / sim.stats.umax + 1e-12);
  });
});
