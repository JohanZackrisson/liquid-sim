// Two-liquid solver on WebGL2: every field is a float texture and every kernel is a full-screen
// fragment shader that writes one texture (shaders.ts). One time step:
//
//   1. Move the interface: geometric VOF with PLIC reconstruction (mixed Youngs-centred normals)
//      and the Weymouth–Yue conservative direction-split advection. The x/y order alternates.
//   2. Curvature of the new interface from height functions, for surface tension (balanced-force CSF).
//   3. Momentum: SSP-RK2 (Heun). Each stage adds advection (3rd-order upwind), viscous stress,
//      surface tension and body forces, then projects onto divergence-free velocities by solving
//      the variable-density pressure equation with geometric multigrid. Both stages use the new
//      interface, which keeps the capillary coupling stable.
//
// Fields (MAC grid, see physics.ts): F (water fraction), U, V (face velocities), P (pressure),
// K (curvature: x = κ, y = weight, z = 1 if from height functions).
// The WebGPU solver (../webgpu/solver.ts) does exactly the same arithmetic.

import {
  DEFAULTS, DIRECT_SOLVE_CELLS, gridLayout, multigridLevels, sorOmega, reductionChain,
  stableTimeStep, advanceBy, tankMotion, bodyForcing, initialVolumeFraction,
  type SimParams, type LevelSize, type TankMotion,
} from '../physics';
import type { Field, FieldName, ProfileResult, RenderView, SimStats, Solver } from '../types';
import { GLKernels, type Texture } from './kernels';
import { ACRYLIC, floorLevel, lightGridSize } from '../acrylic';

interface Level extends LevelSize {
  phi: [Texture, Texture];   // pressure correction, ping-pong
  rhs: Texture;
  bx: Texture; by: Texture;  // 1/ρ on the faces
}

interface MomentumStage {
  U: Texture; V: Texture;           // velocity the right-hand side is evaluated at
  Ubase: Texture; Vbase: Texture;   // u^n, for the averaging in stage 2
  F: Texture;
  wOld: number; wNew: number; dt: number; t: number;
  Uout: Texture; Vout: Texture;
}

export class WebGLSim implements Solver {
  readonly backend = 'webgl2';
  readonly k: GLKernels;
  p: SimParams = { ...DEFAULTS };
  nx = 0; ny = 0; h = 0; Hs = 0;
  time = 0; steps = 0; dtLast = 0;
  /** initial water volume summed on the CPU (cells) */
  V0 = 0;
  stats: SimStats = { vol1: 0, vol0: 0, ke: 0, umax: 0, over: 0 };

  /** F[0] is the current interface; F[1], F[2] receive the two VOF sweeps */
  F: Texture[] = [];
  /** [0]: current velocity, [1]: before projection, [2]: after the first RK stage */
  U: Texture[] = [];
  V: Texture[] = [];
  P: Texture[] = [];   // pressure, ping-pong
  K!: Texture; Kraw!: Texture;
  flux!: { x: Texture; y: Texture };
  levels: Level[] = [];
  reduction: Texture[] = [];
  /** textures of the acrylic look, made on first use after each reset */
  private acrylic: { Fs: Texture; band: Texture; dist: Texture; dtmp: Texture; floor: Texture; light: Texture; tmp: Texture; soft: Texture } | null = null;

  /** speed used for the CFL limit (with a safety margin when it comes from an old reading) */
  private umax = 0;
  private prevUmax = 0;
  /** initial water volume as summed on the GPU (same rounding as later sums) */
  private volume0: number | undefined;
  /** bumped on reset, so readbacks still in flight from before are ignored */
  private generation = 0;
  private pixelBuffers: WebGLBuffer[] = [];
  private pending: { buffer: WebGLBuffer; fence: WebGLSync; generation: number }[] = [];
  private nextBuffer = 0;

  constructor(gl: WebGL2RenderingContext, opts: Partial<SimParams> = {}) {
    this.k = new GLKernels(gl);
    this.reset(opts);
  }

  /** (Re)allocate every field for opts (merged over the current parameters) and start at rest. */
  reset(opts: Partial<SimParams> = {}): void {
    this.p = { ...DEFAULTS, ...this.p, ...opts };
    const p = this.p, k = this.k;
    Object.assign(this, gridLayout(p));
    const { nx, ny, h } = this;
    this.freeTextures();
    const tex = (w: number, hh: number, format?: 'R' | 'RGBA') => k.texture(w, hh, format);
    const three = (w: number, hh: number) => [tex(w, hh), tex(w, hh), tex(w, hh)];

    this.F = three(nx, ny);
    this.U = three(nx + 1, ny);
    this.V = three(nx, ny + 1);
    this.flux = { x: tex(nx + 1, ny), y: tex(nx, ny + 1) };
    this.K = tex(nx, ny, 'RGBA');
    this.Kraw = tex(nx, ny, 'RGBA');
    this.P = [tex(nx, ny), tex(nx, ny)];
    this.levels = multigridLevels(nx, ny, h).map(L => ({
      ...L, phi: [tex(L.w, L.h), tex(L.w, L.h)], rhs: tex(L.w, L.h), bx: tex(L.w + 1, L.h), by: tex(L.w, L.h + 1),
    }));
    this.reduction = reductionChain(nx, ny).map(s => tex(s.w, s.h, 'RGBA'));
    for (const t of [...this.U, ...this.V, ...this.P]) k.clear(t);

    const F0 = initialVolumeFraction(p, nx, ny, h, this.Hs);
    k.upload(this.F[0], F0);
    this.V0 = F0.reduce((a, b) => a + b, 0);
    this.generation++;
    this.time = 0; this.steps = 0; this.dtLast = 0;
    this.umax = 0; this.prevUmax = 0; this.volume0 = undefined;
    this.stats = { vol1: this.V0, vol0: this.V0, ke: 0, umax: 0, over: 0 };
  }

  private freeTextures(): void {
    const all = [...this.F, ...this.U, ...this.V, ...this.P, ...this.reduction,
      ...this.levels.flatMap(L => [...L.phi, L.rhs, L.bx, L.by])];
    if (this.K) all.push(this.K, this.Kraw, this.flux.x, this.flux.y);
    if (this.acrylic) all.push(...Object.values(this.acrylic));
    this.acrylic = null;
    for (const t of all) this.k.deleteTexture(t);
  }

  motion(t: number): TankMotion { return tankMotion(this.p, t); }
  maxStableDt(): number { return stableTimeStep(this.p, this.h, this.umax); }
  advance(T: number, maxSteps = 64): number { return advanceBy(this, T, maxSteps); }

  private get gridSize(): [number, number] { return [this.nx, this.ny]; }
  private get material() {
    const p = this.p;
    return { rho1: p.rho1, rho2: p.rho2, mu1: p.mu1, mu2: p.mu2, sigma: p.sigma, rho0: 0.5 * (p.rho1 + p.rho2) };
  }

  // ---------- one time step ----------

  step(dt: number): void {
    const k = this.k, N = this.gridSize, h = this.h, [U0, U1, U2] = this.U, [V0, V1, V2] = this.V;
    const Fnew = this.p.freezeF ? this.F[0] : this.advectInterface(dt, this.steps % 2 === 1);

    k.run('curvature', this.Kraw, { N, h, tF: Fnew });
    k.run('curvatureFill', this.K, { N, h, tK: this.Kraw });
    this.densityCoefficients(Fnew);

    // stage 1: u1 = P(u^n + dt R(u^n))
    this.momentum({ U: U0, V: V0, Ubase: U0, Vbase: V0, F: Fnew, wOld: 0, wNew: 1, dt, t: this.time, Uout: U1, Vout: V1 });
    this.project(U1, V1, dt, this.p.mgCyclesStage1, U2, V2);
    // stage 2: u^{n+1} = P(u^n/2 + (u1 + dt R(u1))/2)
    this.momentum({ U: U2, V: V2, Ubase: U0, Vbase: V0, F: Fnew, wOld: 0.5, wNew: 0.5, dt, t: this.time + dt, Uout: U1, Vout: V1 });
    this.project(U1, V1, 0.5 * dt, this.p.mgCyclesStage2, U0, V0);

    // make the new interface the current one
    if (Fnew !== this.F[0]) {
      const i = this.F.indexOf(Fnew);
      [this.F[0], this.F[i]] = [this.F[i], this.F[0]];
    }
    this.time += dt; this.steps++; this.dtLast = dt;
  }

  /** Two directional VOF sweeps F[0] → F[1] → F[2]; returns the texture with the result. */
  private advectInterface(dt: number, yFirst: boolean): Texture {
    const k = this.k, N = this.gridSize, h = this.h, Fstart = this.F[0];
    let src = Fstart, dst = this.F[1];
    for (const axis of yFirst ? ['y', 'x'] as const : ['x', 'y'] as const) {
      const vel = axis === 'x' ? this.U[0] : this.V[0], flux = this.flux[axis], A = axis.toUpperCase();
      k.run('flux' + A, flux, { N, h, tF: src, tVel: vel, dt });
      k.run('update' + A, dst, { N, h, tF: src, tFstart: Fstart, tFlux: flux, tVel: vel, dt });
      src = dst; dst = this.F[2];
    }
    return src;
  }

  private momentum(s: MomentumStage): void {
    const f = bodyForcing(this.p, this.Hs, s.t);
    const uniforms = {
      N: this.gridSize, h: this.h, tU: s.U, tV: s.V, tUbase: s.Ubase, tVbase: s.Vbase, tF: s.F, tK: this.K, tP: this.P[0],
      wOld: s.wOld, wNew: s.wNew, dt: s.dt, dtProj: s.wNew * s.dt, advect: this.p.noAdvection ? 0 : 1,
      gEff: f.G, omega: f.thd, alpha: f.thdd, pivot: f.pivot, ...this.material,
    };
    this.k.run('momentumU', s.Uout, uniforms);
    this.k.run('momentumV', s.Vout, uniforms);
  }

  /** β = 1/ρ on the faces of every multigrid level. Depends only on F, so once per step. */
  private densityCoefficients(F: Texture): void {
    const k = this.k, p = this.p, lv = this.levels, L0 = lv[0];
    k.run('betaX', L0.bx, { N: [L0.w, L0.h], tF: F, rho1: p.rho1, rho2: p.rho2 });
    k.run('betaY', L0.by, { N: [L0.w, L0.h], tF: F, rho1: p.rho1, rho2: p.rho2 });
    for (let l = 1; l < lv.length; l++) {
      k.run('coarsenBetaX', lv[l].bx, { N: [lv[l].w, lv[l].h], tBeta: lv[l - 1].bx });
      k.run('coarsenBetaY', lv[l].by, { N: [lv[l].w, lv[l].h], tBeta: lv[l - 1].by });
    }
  }

  /** Make (Us, Vs) divergence-free into (Uout, Vout), and add the correction to the pressure. */
  private project(Us: Texture, Vs: Texture, dtProj: number, cycles: number, Uout: Texture, Vout: Texture): void {
    const k = this.k, N = this.gridSize, h = this.h, L0 = this.levels[0];
    k.run('divergence', L0.rhs, { N, h, tU: Us, tV: Vs });
    for (let c = 0; c < cycles; c++) this.vcycle(0, c === 0);
    const phi = L0.phi[0];
    k.run('correctU', Uout, { N, h, tU: Us, tPhi: phi, tBx: L0.bx });
    k.run('correctV', Vout, { N, h, tV: Vs, tPhi: phi, tBy: L0.by });
    k.run('addPressure', this.P[1], { N, tP: this.P[0], tPhi: phi, scale: 1 / dtProj });
    this.P.reverse();
  }

  /** n red-black Gauss–Seidel sweeps on level l. zeroGuess: treat the current φ as zero. */
  private smooth(l: number, n: number, zeroGuess = false): void {
    const L = this.levels[l], N = [L.w, L.h];
    for (let s = 0; s < n; s++) for (let color = 0; color < 2; color++) {
      const zero = zeroGuess && s === 0 && color === 0 ? 1 : 0;
      this.k.run('smooth', L.phi[1], { N, h: L.hl, tPhi: L.phi[0], tRhs: L.rhs, tBx: L.bx, tBy: L.by, color, zeroGuess: zero });
      L.phi.reverse();
    }
  }

  private vcycle(l: number, zeroGuess = true): void {
    const k = this.k, L = this.levels[l], p = this.p;
    if (l === this.levels.length - 1) {
      if (L.w * L.h <= DIRECT_SOLVE_CELLS) {
        k.run('coarseSolve', L.phi[0], { N: [L.w, L.h], h: L.hl, sorOmega: sorOmega(L.w, L.h), tRhs: L.rhs, tBx: L.bx, tBy: L.by });
      } else {
        this.smooth(l, p.coarseSweeps, zeroGuess);
      }
      return;
    }
    this.smooth(l, p.preSmooth, zeroGuess);
    const C = this.levels[l + 1];
    k.run('restrictResidual', C.rhs, { N: [C.w, C.h], Nfine: [L.w, L.h], hFine: L.hl, tPhi: L.phi[0], tRhs: L.rhs, tBx: L.bx, tBy: L.by });
    this.vcycle(l + 1, true);
    k.run('prolong', L.phi[1], { N: [L.w, L.h], Ncoarse: [C.w, C.h], tPhi: L.phi[0], tCoarse: C.phi[0] });
    L.phi.reverse();
    this.smooth(l, p.postSmooth);
  }

  // ---------- statistics ----------

  private runReduction(): Texture {
    const k = this.k, p = this.p, R = this.reduction;
    k.run('stats', R[0], { N: this.gridSize, h: this.h, tF: this.F[0], tU: this.U[0], tV: this.V[0], rho1: p.rho1, rho2: p.rho2 });
    for (let i = 1; i < R.length; i++) k.run('reduce', R[i], { N: [R[i].w, R[i].h], Nin: [R[i - 1].w, R[i - 1].h], tIn: R[i - 1] });
    return R[R.length - 1];
  }

  /** r = [water volume, kinetic energy, max speed, worst out-of-range F] */
  private acceptStats(r: Float32Array, cflMargin: boolean): void {
    if (this.volume0 === undefined) this.volume0 = r[0];
    this.umax = cflMargin ? 1.15 * Math.max(r[2], this.prevUmax) : r[2];
    this.prevUmax = r[2];
    this.stats = { vol1: r[0], vol0: this.volume0, ke: r[1], umax: r[2], over: r[3] };
  }

  /** Blocking: waits for the GPU and returns the statistics. */
  computeStats(): SimStats {
    this.acceptStats(this.k.read(this.runReduction()), false);
    return this.stats;
  }

  /**
   * Non-blocking: the result is copied into a pixel buffer and picked up on a later call once a
   * fence says the GPU has finished, so the CPU never waits. Because the reading is a frame or two
   * old, the CFL limit uses the larger of the last two readings plus 15%.
   */
  computeStatsAsync(): SimStats {
    const gl = this.k.gl;
    if (!this.pixelBuffers.length) {
      this.pixelBuffers = [0, 1].map(() => {
        const b = gl.createBuffer()!;
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, 16, gl.STREAM_READ);
        return b;
      });
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
    // collect finished readbacks, oldest first
    while (this.pending.length && gl.getSyncParameter(this.pending[0].fence, gl.SYNC_STATUS) === gl.SIGNALED) {
      const q = this.pending.shift()!, r = new Float32Array(4);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, q.buffer);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, r);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      gl.deleteSync(q.fence);
      if (q.generation === this.generation) this.acceptStats(r, true);
    }
    if (this.pending.length >= 2) return this.stats;   // both buffers still in flight
    const last = this.runReduction(), buffer = this.pixelBuffers[this.nextBuffer];
    this.nextBuffer ^= 1;
    gl.bindFramebuffer(gl.FRAMEBUFFER, last.fb);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buffer);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.pending.push({ buffer, fence: gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)!, generation: this.generation });
    gl.flush();
    return this.stats;
  }

  /** Read a field back to the CPU (first channel; all four in rgba). */
  readField(name: FieldName): Field {
    const T = { F: this.F[0], U: this.U[0], V: this.V[0], P: this.P[0], K: this.K }[name];
    const rgba = this.k.read(T), data = new Float32Array(T.w * T.h);
    for (let i = 0; i < data.length; i++) data[i] = rgba[4 * i];
    return { data, w: T.w, h: T.h, rgba };
  }

  // ---------- drawing ----------

  render(o: RenderView): void {
    if (o.look && o.look !== 'classic' && o.mode === 0) { this.renderAcrylic(o); return; }
    this.k.run('render', null, {
      tF: this.F[0], tU: this.U[0], tV: this.V[0], N: this.gridSize, h: this.h, L: this.p.L, Hs: this.Hs,
      res: o.res, view: [...o.view, 0], X: o.X, th: o.th, pivot: [this.p.L / 2, this.p.pivotY * this.Hs], mode: o.mode, wall: o.wall,
    });
  }

  /** The acrylic look: smooth F, find the mixing band, trace the lamp light, soften it, shade. */
  private renderAcrylic(o: RenderView): void {
    const k = this.k, N = this.gridSize, h = this.h, p = this.p;
    const [lw, lh] = lightGridSize(this.nx, this.ny), fr = ACRYLIC.floorRows;
    const A = this.acrylic ??= {
      Fs: k.texture(this.nx, this.ny, 'R16F'), band: k.texture(this.nx, 1, 'RGBA'),
      dist: k.texture(this.nx, this.ny, 'RGBA'), dtmp: k.texture(this.nx, this.ny), floor: k.texture(lw, ACRYLIC.floorRays, 'RGBA'),
      light: k.texture(lw, lh + fr, 'RGBA'), tmp: k.texture(lw, lh + fr, 'RGBA'), soft: k.texture(lw, lh + fr, 'RGBA'),
    };
    const sres = [lw, lh + fr], lres = [lw, lh];
    const floorU = { floorRows: fr, floorDepth: ACRYLIC.floorDepth, floorMargin: ACRYLIC.floorMargin };
    k.run('acSmooth', A.Fs, { tF: this.F[0], N });
    k.run('acColumns', A.band, { tFs: A.Fs, N, h });
    k.run('acDist', A.dtmp, { tSrc: A.Fs, N, stage: 0 });
    k.run('acDist', A.dist, { tSrc: A.dtmp, tCols: A.band, N, stage: 1 });
    const lightU = {
      tFs: A.Fs, tStep: A.dist, N, h, L: p.L, Hs: this.Hs, th: o.th, time: this.time, W: ACRYLIC.wall * p.L, lres,
      lampSigma: ACRYLIC.lampSigma, spread: ACRYLIC.spread, boost: ACRYLIC.refractionBoost, ripple: ACRYLIC.ripple, fill: ACRYLIC.fill, rays: ACRYLIC.rays,
      floorRays: ACRYLIC.floorRays, floorSpread: ACRYLIC.floorSpread, fres: [A.floor.w, A.floor.h], ...floorU,
    };
    // the floor table first (tFloor is unused there, but must not be the texture being drawn)
    k.run('acLight', A.floor, { ...lightU, tFloor: A.light, tableMode: 1 });
    k.run('acLight', A.light, { ...lightU, tFloor: A.floor, tableMode: 0 });
    k.run('acSoften', A.tmp, { tSrc: A.light, dir: [1, 0], sres, sigma: ACRYLIC.soften, split: lh });
    k.run('acSoften', A.soft, { tSrc: A.tmp, dir: [0, 1], sres, sigma: ACRYLIC.soften, split: lh });
    const dark = o.look === 'acrylic-dark';
    k.run('acShade', null, {
      tF: this.F[0], tLight: A.soft, N, h, L: p.L, Hs: this.Hs, res: o.res, lres, ...floorU, view: [...o.view, 0],
      X: o.X, th: o.th, pivot: [p.L / 2, p.pivotY * this.Hs], wall: Math.max(ACRYLIC.wall * p.L, 3 * o.view[2]),
      shafts: (o.shafts ?? 0.2) * (dark ? 2 : 1), scatter: dark ? ACRYLIC.scatter.dark : ACRYLIC.scatter.light, bgMode: dark ? 1 : 0,
      floorY: floorLevel(p.L, this.Hs, p.pivotY, p.rollAmp, o.view[2]),
    });
  }

  // ---------- profiling ----------

  /**
   * Times each phase of a step n times, waiting for the GPU before and after. The phases write
   * only scratch textures, so the simulation state is not changed.
   */
  profile(n = 20): ProfileResult {
    const k = this.k, gl = k.gl, pixel = new Float32Array(4), tiny = this.reduction[this.reduction.length - 1];
    const sync = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, tiny.fb); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pixel); };
    let passes = 0;
    k.onRun = () => { passes++; };
    const time = (f: () => void, reps = n) => {
      f(); sync(); passes = 0;
      const t0 = performance.now();
      for (let r = 0; r < reps; r++) f();
      sync();
      return { ms: (performance.now() - t0) / reps, passes: passes / reps };
    };
    const N = this.gridSize, h = this.h, dt = Math.min(this.maxStableDt(), 0.002), L0 = this.levels[0];
    try {
      const vof = time(() => this.advectInterface(dt, false));
      const curvature = time(() => {
        k.run('curvature', this.Kraw, { N, h, tF: this.F[0] });
        k.run('curvatureFill', this.K, { N, h, tK: this.Kraw });
      });
      const coefficients = time(() => this.densityCoefficients(this.F[0]));
      const momentum = time(() => this.momentum({ U: this.U[0], V: this.V[0], Ubase: this.U[0], Vbase: this.V[0], F: this.F[0], wOld: 0, wNew: 1, dt, t: this.time, Uout: this.U[1], Vout: this.V[1] }));
      const vcycle = time(() => { k.run('divergence', L0.rhs, { N, h, tU: this.U[1], tV: this.V[1] }); this.vcycle(0, true); });
      const correction = time(() => {
        const phi = L0.phi[0];
        k.run('correctU', this.U[2], { N, h, tU: this.U[1], tPhi: phi, tBx: L0.bx });
        k.run('correctV', this.V[2], { N, h, tV: this.V[1], tPhi: phi, tBy: L0.by });
        k.run('addPressure', this.P[1], { N, tP: this.P[0], tPhi: phi, scale: 0 });
      });
      const smoothPerLevel = this.levels.slice(0, -1).map((L, l) => ({ level: L.w + 'x' + L.h, msPerSweep: time(() => this.smooth(l, 1)).ms }));
      const emptyPassUs = 1000 * time(() => k.run('copyRGBA', tiny, { N: [1, 1], tIn: this.reduction[0] }), n * 20).ms;
      const fullGridPassUs = 1000 * time(() => k.run('copyRGBA', this.reduction[0], { N, tIn: this.K }), n * 5).ms;
      // per step: 2 momentum stages and corrections, mgCyclesStage1 + mgCyclesStage2 V-cycles
      const cycles = this.p.mgCyclesStage1 + this.p.mgCyclesStage2;
      const weighted: [{ ms: number; passes: number }, number][] =
        [[vof, 1], [curvature, 1], [coefficients, 1], [momentum, 2], [vcycle, cycles], [correction, 2]];
      const info = gl.getExtension('WEBGL_debug_renderer_info');
      return {
        vof, curvature, coefficients, momentum, vcycle, correction, smoothPerLevel, emptyPassUs, fullGridPassUs,
        perStepEstimateMs: weighted.reduce((s, [t, w]) => s + w * t.ms, 0),
        passesPerStep: weighted.reduce((s, [t, w]) => s + w * t.passes, 0),
        grid: this.nx + 'x' + this.ny, dt: this.maxStableDt(),
        renderer: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
      };
    } finally {
      k.onRun = null;
    }
  }
}
