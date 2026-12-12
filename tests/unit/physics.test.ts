// Engine-independent helpers in src/sim/physics.ts.
import { describe, expect, it } from 'vitest';
import {
  DEFAULTS, DIRECT_SOLVE_CELLS, advanceBy, bodyForcing, cutVolume, gridLayout, initialVolumeFraction,
  interfacialOmega, multigridLevels, reductionChain, sorOmega, stableTimeStep, tankMotion, type SimParams,
} from '../../src/sim/physics';

const params = (over: Partial<SimParams> = {}): SimParams => ({ ...DEFAULTS, ...over });
const sum = (a: Float32Array) => a.reduce((s, v) => s + v, 0);

describe('cutVolume (area of the unit square below a line)', () => {
  const normals = [[0.5, 0.5], [0.2, 0.8], [0.9, 0.1], [1, 0], [0.37, 0.63]];

  it('is 0 below the square and 1 above it', () => {
    for (const [m1, m2] of normals) {
      expect(cutVolume(m1, m2, -0.1)).toBe(0);
      expect(cutVolume(m1, m2, 1.1)).toBe(1);
    }
  });

  it('is point-symmetric: V(a) + V(1 - a) = 1', () => {
    for (const [m1, m2] of normals) for (let a = 0; a <= 1; a += 0.05) {
      expect(cutVolume(m1, m2, a) + cutVolume(m1, m2, 1 - a)).toBeCloseTo(1, 12);
    }
  });

  it('does not depend on which component is which', () => {
    for (const [m1, m2] of normals) for (let a = 0; a <= 1; a += 0.1) {
      expect(cutVolume(m1, m2, a)).toBeCloseTo(cutVolume(m2, m1, a), 12);
    }
  });

  it('increases with the line constant', () => {
    for (const [m1, m2] of normals) {
      let prev = -1;
      for (let a = 0; a <= 1; a += 0.01) { const v = cutVolume(m1, m2, a); expect(v).toBeGreaterThanOrEqual(prev); prev = v; }
    }
  });

  it('matches the exact triangle area for a 45° line', () => {
    // x/2 + y/2 = a  cuts off a right triangle with legs 2a when a < 1/2
    expect(cutVolume(0.5, 0.5, 0.2)).toBeCloseTo((2 * 0.2) ** 2 / 2, 12);
  });
});

describe('initialVolumeFraction', () => {
  const setup = (over: Partial<SimParams>) => {
    const p = params({ nx: 64, L: 0.5, H: 0.125, ...over });
    const g = gridLayout(p);
    return { g, F: initialVolumeFraction(p, g.nx, g.ny, g.h, g.Hs) };
  };

  it('fills the lower half for a flat interface', () => {
    const { g, F } = setup({});
    expect(sum(F)).toBeCloseTo(g.nx * g.ny / 2, 3);
    expect(F[0]).toBe(1);                               // bottom-left cell: water
    expect(F[F.length - 1]).toBe(0);                    // top-right cell: oil
  });

  it('keeps half the tank full of water when tilted (the line passes through the centre)', () => {
    for (const initTilt of [-8, 3, 8]) {
      const { g, F } = setup({ initTilt });
      expect(sum(F) / (g.nx * g.ny)).toBeCloseTo(0.5, 5);
    }
  });

  it('keeps half the tank full of water for a cosine wave', () => {
    const { g, F } = setup({ initWaveAmp: 0.01, initWaveMode: 1 });
    expect(sum(F) / (g.nx * g.ny)).toBeCloseTo(0.5, 4);
  });

  it('gives a drop of area πR²', () => {
    const R = 0.02;
    const { g, F } = setup({ init: 'drop', dropR: R, L: 0.1, H: 0.1 });
    expect(sum(F) * g.h * g.h / (Math.PI * R * R)).toBeCloseTo(1, 3);
  });

  it('stays within [0, 1]', () => {
    const { F } = setup({ initTilt: 5 });
    for (const v of F) { expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThanOrEqual(1); }
  });
});

describe('grid and multigrid layout', () => {
  it('rounds the grid so it halves cleanly', () => {
    for (const nx of [100, 256, 500, 1024]) {
      const g = gridLayout(params({ nx }));
      expect(g.nx % 16).toBe(0);
      expect(g.ny % 8).toBe(0);
      expect(g.h).toBeCloseTo(DEFAULTS.L / g.nx, 15);
      expect(g.Hs).toBeCloseTo(g.ny * g.h, 15);
    }
  });

  it('coarsens down to a level small enough for the direct solve', () => {
    for (const nx of [256, 512, 768, 1024]) {
      const g = gridLayout(params({ nx }));
      const levels = multigridLevels(g.nx, g.ny, g.h);
      const last = levels[levels.length - 1];
      expect(last.w * last.h).toBeLessThanOrEqual(DIRECT_SOLVE_CELLS);
      levels.slice(1).forEach((L, i) => {
        expect(L.w * 2).toBe(levels[i].w);
        expect(L.hl).toBeCloseTo(levels[i].hl * 2, 15);
      });
    }
  });

  it('reduces the statistics down to one value', () => {
    const chain = reductionChain(512, 128);
    expect(chain[0]).toEqual({ w: 512, h: 128 });
    expect(chain[chain.length - 1]).toEqual({ w: 1, h: 1 });
  });

  it('uses an over-relaxation factor between 1 and 2', () => {
    expect(sorOmega(8, 8)).toBeGreaterThan(1);
    expect(sorOmega(8, 8)).toBeLessThan(2);
  });
});

describe('tank motion', () => {
  const finiteDifference = (f: (t: number) => number, t: number, d = 1e-4) => (f(t + d) - f(t - d)) / (2 * d);

  it('has consistent derivatives, including during the ramp-up', () => {
    const p = params({ swayAmp: 0.05, rollAmp: 3, period: 4, ramp: 2 });
    for (const t of [0.3, 1.1, 1.9, 2.5, 5.2]) {
      const m = tankMotion(p, t);
      expect(m.thd).toBeCloseTo(finiteDifference(s => tankMotion(p, s).th, t), 6);
      expect(m.thdd).toBeCloseTo(finiteDifference(s => tankMotion(p, s).thd, t), 5);
      expect(m.Xdd).toBeCloseTo(finiteDifference(s => finiteDifference(r => tankMotion(p, r).X, s), t), 3);
    }
  });

  it('starts at rest when ramped', () => {
    const m = tankMotion(params({ swayAmp: 0.05, rollAmp: 3, ramp: 2 }), 0);
    expect(m).toEqual({ X: 0, Xdd: 0, th: 0, thd: 0, thdd: 0 });
  });

  it('reaches the full amplitude', () => {
    const p = params({ rollAmp: 2, period: 4 });
    expect(tankMotion(p, 1).th).toBeCloseTo(2 * Math.PI / 180, 12);   // a quarter period
  });
});

describe('bodyForcing', () => {
  it('is plain gravity for a tank at rest', () => {
    const f = bodyForcing(params(), 0.25, 1);
    expect(f.G[0]).toBeCloseTo(0, 15);
    expect(f.G[1]).toBeCloseTo(-DEFAULTS.g, 15);
    expect(f.thd).toBe(0);
  });

  it('rotates gravity into the tank frame without changing its size', () => {
    const p = params({ rollAmp: 10, period: 4 });
    const f = bodyForcing(p, 0.25, 1);                 // tilted by +10°
    expect(Math.hypot(...f.G)).toBeCloseTo(DEFAULTS.g, 12);
    expect(f.G[0]).toBeCloseTo(-DEFAULTS.g * Math.sin(10 * Math.PI / 180), 12);
  });

  it('places the pivot at pivotY of the tank height', () => {
    expect(bodyForcing(params({ pivotY: 0.25 }), 0.2, 0).pivot).toEqual([DEFAULTS.L / 2, 0.05]);
  });
});

describe('stableTimeStep', () => {
  it('is the smallest of the capillary, viscous and advective limits', () => {
    const p = params(), h = 1 / 512;
    const slow = stableTimeStep(p, h, 0);
    const fast = stableTimeStep(p, h, 10);
    expect(fast).toBeCloseTo(p.cfl * h / 10, 15);      // advection limits at 10 m/s
    expect(slow).toBeGreaterThan(fast);
    expect(stableTimeStep(params({ sigma: 0.2 }), h, 0)).toBeLessThan(slow);   // stiffer capillary waves
  });
});

describe('advanceBy', () => {
  it('covers the interval with equal steps no larger than the stable step', () => {
    const dts: number[] = [];
    const sim = { maxStableDt: () => 0.003, step: (dt: number) => { dts.push(dt); } };
    expect(advanceBy(sim, 0.01, 100)).toBe(4);
    expect(dts.reduce((a, b) => a + b, 0)).toBeCloseTo(0.01, 15);
    for (const dt of dts) expect(dt).toBeCloseTo(0.0025, 15);
  });

  it('stops at maxSteps', () => {
    const sim = { maxStableDt: () => 0.001, step: () => {} };
    expect(advanceBy(sim, 1, 7)).toBe(7);
  });
});

describe('interfacialOmega (linear two-layer theory)', () => {
  const water = { rho1: 998, rho2: 850, h1: 0.1, h2: 0.1, sigma: 0, g: 9.81 };

  it('is zero for equal densities without surface tension', () => {
    expect(interfacialOmega(10, { ...water, rho2: 998 })).toBe(0);
  });

  it('matches the deep-layer limit ω² = (ρ1 - ρ2) g k / (ρ1 + ρ2)', () => {
    const k = 200;   // kh = 20: both layers effectively infinitely deep
    expect(interfacialOmega(k, water) ** 2).toBeCloseTo((998 - 850) * 9.81 * k / (998 + 850), 6);
  });

  it('gives the 6.6 s resonance of the default tank', () => {
    const T = 2 * Math.PI / interfacialOmega(Math.PI / 1.0, { ...water, h1: 0.125, h2: 0.125, sigma: 0.05 });
    expect(T * 1.012).toBeCloseTo(6.6, 1);
  });
});
