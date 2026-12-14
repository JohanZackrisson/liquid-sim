// Engine-independent physics and setup shared by the WebGL2 and WebGPU solvers:
// default parameters, tank motion, the time-step limit, grid layout and the initial interface.
//
// Conventions used everywhere in this project
//   - Liquid 1 is water (the heavier, lower layer); liquid 2 is oil.
//   - F is the volume fraction of liquid 1 in a cell: 1 = all water, 0 = all oil.
//   - The equations are solved in the tank's own (body) frame, so the walls never move;
//     the motion of the tank enters only as extra body forces.
//   - Grid: nx × ny square cells of size h. MAC staggering: F and pressure at cell centres,
//     u on vertical faces ((nx+1) × ny values), v on horizontal faces (nx × (ny+1) values).

export type InitialInterface = 'flat' | 'drop';

export interface SimParams {
  L: number; H: number; nx: number;
  rho1: number; mu1: number; rho2: number; mu2: number; sigma: number; g: number;
  swayAmp: number; rollAmp: number; period: number; ramp: number; pivotY: number;
  cfl: number; capf: number; mgCyclesStage1: number; mgCyclesStage2: number;
  preSmooth: number; postSmooth: number; coarseSweeps: number;
  /** WebGPU: the multigrid stops at the first level with at most this many cells (≤ SMALL_SOLVE_CELLS) */
  coarseCells: number;
  init: InitialInterface; initTilt: number; initWaveAmp: number; initWaveMode: number; dropR: number;
  /** debugging: keep the interface fixed */
  freezeF?: boolean;
  /** debugging: switch off momentum advection */
  noAdvection?: boolean;
  /**
   * When set, the tank's motion comes from outside (e.g. a phone's accelerometer) instead of the
   * sinusoidal sway and roll: the drive gives the body forces at any time, and the tank is drawn
   * still (it moves with the screen).
   */
  drive?: Drive | null;
}

/**
 * An external source of tank motion. forcing(t) must be defined for any t at or after the last
 * time the owner updated it (the solvers ask for the start and end of each step).
 */
export interface Drive {
  /** G: specific body force in the tank frame (m/s²); thd, thdd: tank rotation rate and acceleration */
  forcing(t: number): { G: [number, number]; thd: number; thdd: number };
}

export const DEFAULTS: SimParams = {
  // tank (m) and grid resolution (cells along the length)
  L: 1.0, H: 0.25, nx: 512,

  // liquids (SI units)
  rho1: 998, mu1: 1.0e-3,      // water at 20 °C
  rho2: 850, mu2: 0.030,       // light mineral oil
  sigma: 0.050,                // interfacial tension (N/m)
  g: 9.81,

  // forcing: horizontal sway (m) and/or roll about a pivot (degrees), sinusoidal
  swayAmp: 0.0, rollAmp: 0.0, period: 6.0,
  ramp: 0.0,                   // seconds over which the forcing amplitude is faded in
  pivotY: 0.5,                 // roll pivot height, as a fraction of the tank height

  // numerics
  cfl: 0.5,                    // advective Courant number (the interface advection needs ≤ 0.5)
  capf: 1.41,                  // factor on the capillary time-step limit (1.41: Basilisk's limit)
  mgCyclesStage1: 1,           // multigrid V-cycles in the first Runge–Kutta stage
  mgCyclesStage2: 2,           // ... and in the second (final) one
  preSmooth: 2, postSmooth: 2, // red-black Gauss–Seidel sweeps before / after coarse correction
  coarseSweeps: 12,            // only used if the coarsest level is too big for the direct solve
  coarseCells: 576,            // WebGPU: size of the coarsest level, solved in one workgroup

  // initial interface: 'flat' (optionally tilted by initTilt degrees, or a cosine wave), or 'drop'
  init: 'flat', initTilt: 0, initWaveAmp: 0, initWaveMode: 1, dropR: 0.02,
};

// The coarsest multigrid level is solved inside a single shader when it has at most this many cells.
export const DIRECT_SOLVE_CELLS = 64;
// The WebGPU solver instead stops at the first level with at most p.coarseCells cells and solves
// it with red-black SOR in one workgroup (shared memory), in a single dispatch, saving the passes
// of the levels below. The solve runs on one group of GPU cores, so it must stay small: 2,304
// cells cost about 1 ms on an Apple GPU. This is the largest size the shared memory holds.
export const SMALL_SOLVE_CELLS = 2304;

// ---------- grid ----------

// Cell counts are rounded so that the grid halves cleanly for several multigrid levels.
export interface GridLayout { nx: number; ny: number; h: number; Hs: number }
export interface LevelSize { w: number; h: number; hl: number }

export function gridLayout(p: SimParams): GridLayout {
  const nx = Math.max(16, Math.round(p.nx / 16) * 16);
  const h = p.L / nx;
  const ny = Math.max(8, Math.round(p.H / h / 8) * 8);
  return { nx, ny, h, Hs: ny * h }; // Hs: tank height actually simulated (a whole number of cells)
}

// Multigrid hierarchy: halve the grid until it is odd-sized or small enough for the direct solve.
export function multigridLevels(nx: number, ny: number, h: number, coarsest = DIRECT_SOLVE_CELLS): LevelSize[] {
  const levels: LevelSize[] = [];
  let w = nx, hh = ny, hl = h;
  for (;;) {
    levels.push({ w, h: hh, hl });
    if (w % 2 || hh % 2 || w * hh <= coarsest || hh <= 1) break;
    w /= 2; hh /= 2; hl *= 2;
  }
  return levels;
}

// Over-relaxation factor used by the direct solve of the coarsest level.
export const sorOmega = (w: number, h: number): number => 2 / (1 + Math.sin(Math.PI / Math.max(w, h)));

// Sizes of the 4:1 reduction chain that sums the statistics down to a single value.
export function reductionChain(nx: number, ny: number): { w: number; h: number }[] {
  const sizes = [{ w: nx, h: ny }];
  let w = nx, h = ny;
  while (w > 1 || h > 1) { w = Math.ceil(w / 4); h = Math.ceil(h / 4); sizes.push({ w, h }); }
  return sizes;
}

// ---------- time step ----------

// Largest stable time step: the smallest of the capillary-wave limit (Brackbill et al.),
// the explicit-viscosity limit and the advective CFL limit.
export function stableTimeStep(p: SimParams, h: number, umax: number): number {
  const l = timeStepLimits(p, h, umax);
  return Math.min(l.capillary, l.viscous, l.advective);
}

/**
 * The three limits on the time step (s): the shortest capillary wave (√(ρ̄h³/2πσ), times p.capf;
 * Basilisk uses √(ρ̄h³/πσ), i.e. capf = √2), explicit viscosity, and the advective CFL condition
 * (p.cfl·h/umax; the interface advection is designed for CFL ≤ 0.5).
 */
export function timeStepLimits(p: SimParams, h: number, umax: number): { capillary: number; viscous: number; advective: number } {
  const capillary = Math.sqrt((p.rho1 + p.rho2) * 0.5 * h ** 3 / (2 * Math.PI * Math.max(p.sigma, 1e-12))) * p.capf;
  const nuMax = Math.max(p.mu1 / p.rho1, p.mu2 / p.rho2);
  const viscous = 0.8 * h * h / (4 * nuMax);
  const advective = p.cfl * h / Math.max(umax, 1e-6);
  return { capillary, viscous, advective };
}

// Split a time interval T into equal steps no larger than the stable step, and run them.
// Returns the number of steps taken (at most maxSteps).
export function advanceBy(sim: { maxStableDt(): number; step(dt: number): void }, T: number, maxSteps: number): number {
  let n = 0, left = T;
  while (left > 1e-9 && n < maxSteps) {
    const steps = Math.ceil(left / sim.maxStableDt() - 1e-9);
    const dt = left / steps;
    sim.step(dt); left -= dt; n++;
  }
  return n;
}

// ---------- tank motion ----------

// Position, angle and their derivatives at time t.
// X: sway displacement (m); th: roll angle (rad), with dots for time derivatives.
// When p.ramp > 0 the amplitude is faded in with a half-cosine over p.ramp seconds.
export interface TankMotion { X: number; Xdd: number; th: number; thd: number; thdd: number }

export function tankMotion(p: SimParams, t: number): TankMotion {
  if (p.drive) return { X: 0, Xdd: 0, th: 0, thd: 0, thdd: 0 };   // drawn still; see bodyForcing
  const w = 2 * Math.PI / p.period;
  let env = 1, envd = 0, envdd = 0;
  if (p.ramp > 0 && t < p.ramp) {
    const k = Math.PI / p.ramp;
    env = 0.5 - 0.5 * Math.cos(k * t);
    envd = 0.5 * k * Math.sin(k * t);
    envdd = 0.5 * k * k * Math.cos(k * t);
  }
  const s = Math.sin(w * t), c = Math.cos(w * t);
  // d²/dt² of env·sin(wt)
  const shapeDD = envdd * s + 2 * envd * w * c - env * w * w * s;
  const roll = p.rollAmp * Math.PI / 180;
  return {
    X: p.swayAmp * env * s,
    Xdd: p.swayAmp * shapeDD,
    th: roll * env * s,
    thd: roll * (envd * s + env * w * c),
    thdd: roll * shapeDD,
  };
}

// Forces per unit mass in the tank frame at time t.
//   G     : gravity minus the sway acceleration, rotated into the tank frame
//   thd   : roll rate (gives the centrifugal and Coriolis terms)
//   thdd  : roll acceleration (gives the Euler term)
//   pivot : roll axis position in tank coordinates
export interface BodyForcing { G: [number, number]; thd: number; thdd: number; pivot: [number, number] }

export function bodyForcing(p: SimParams, Hs: number, t: number): BodyForcing {
  if (p.drive) {
    const d = p.drive.forcing(t);
    return { G: d.G, thd: d.thd, thdd: d.thdd, pivot: [p.L / 2, p.pivotY * Hs] };
  }
  const m = tankMotion(p, t);
  const gx = -m.Xdd, gy = -p.g, c = Math.cos(m.th), s = Math.sin(m.th);
  return {
    G: [c * gx + s * gy, -s * gx + c * gy],
    thd: m.thd, thdd: m.thdd,
    pivot: [p.L / 2, p.pivotY * Hs],
  };
}

// ---------- theory ----------

// Linear inviscid dispersion relation for interfacial waves between two layers under a rigid lid
// (lower layer 1, thickness h1; upper layer 2, thickness h2). Returns the angular frequency.
export interface TwoLayers { rho1: number; rho2: number; h1: number; h2: number; sigma: number; g: number }

export function interfacialOmega(k: number, { rho1, rho2, h1, h2, sigma, g }: TwoLayers): number {
  return Math.sqrt(((rho1 - rho2) * g * k + sigma * k ** 3) / (rho1 / Math.tanh(k * h1) + rho2 / Math.tanh(k * h2)));
}

// ---------- initial interface ----------

// Area of the unit square below the line m1·x + m2·y = a, for m1, m2 >= 0 and m1 + m2 = 1
// (the standard PLIC "volume from line constant" formula).
export function cutVolume(m1: number, m2: number, a: number): number {
  if (a <= 0) return 0;
  if (a >= 1) return 1;
  const mn = Math.min(m1, m2), mx = Math.max(m1, m2);
  if (a < mn) return a * a / (2 * mn * mx);
  if (a <= mx) return (a - 0.5 * mn) / mx;
  const b = 1 - a;
  return 1 - b * b / (2 * mn * mx);
}

// Fraction of the unit cell below the line y = c + slope·x (cell units).
function fractionBelowLine(slope: number, c: number): number {
  let mx = -slope, my = 1, a = c;
  if (mx < 0) { a -= mx; mx = -mx; }
  const s = mx + my;
  return cutVolume(mx / s, my / s, a / s);
}

// Initial water volume fraction in every cell, row by row (index j*nx + i).
export function initialVolumeFraction(p: SimParams, nx: number, ny: number, h: number, Hs: number): Float32Array<ArrayBuffer> {
  const F = new Float32Array(nx * ny);
  const slope = Math.tan((p.initTilt || 0) * Math.PI / 180);
  const L = p.L, A = p.initWaveAmp || 0, k = (p.initWaveMode || 1) * Math.PI / L;
  const S = 64; // sub-samples per cell side for curved interfaces
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let v: number;
    if (p.init === 'drop') {
      // circular drop of water, radius dropR, at the centre of the tank
      const R = p.dropR, cx = L / 2, cy = Hs / 2;
      let inside = 0;
      for (let a = 0; a < S; a++) for (let b = 0; b < S; b++) {
        const x = (i + (a + 0.5) / S) * h, y = (j + (b + 0.5) / S) * h;
        if ((x - cx) ** 2 + (y - cy) ** 2 < R * R) inside++;
      }
      v = inside / (S * S);
    } else if (A) {
      // standing-wave start: interface at Hs/2 + A cos(kx)
      let s = 0;
      for (let a = 0; a < S; a++) {
        const x = (i + (a + 0.5) / S) * h, yI = Hs / 2 + A * Math.cos(k * x);
        s += Math.min(1, Math.max(0, (yI - j * h) / h));
      }
      v = s / S;
    } else {
      // flat interface through the tank centre, tilted by initTilt: y <= Hs/2 + slope (x - L/2)
      const c = (Hs / 2 - j * h + slope * (i * h - L / 2)) / h;
      v = fractionBelowLine(slope, c);
    }
    F[j * nx + i] = v;
  }
  return F;
}
