// The same solver as ../webgl/solver.ts, on WebGPU compute shaders (kernels.ts). The algorithm
// and the floating-point arithmetic are identical; what differs is the plumbing:
//   - fields are storage buffers, every kernel is a compute dispatch,
//   - a whole time step is recorded into a single compute pass and submitted once,
//   - red-black smoothing works in place (no ping-pong copies),
//   - all bind groups are built once per reset, so a step only records dispatches.

import {
  DEFAULTS, SMALL_SOLVE_CELLS, gridLayout, multigridLevels, sorOmega, reductionChain,
  stableTimeStep, advanceBy, tankMotion, bodyForcing, initialVolumeFraction,
  type SimParams, type LevelSize, type TankMotion,
} from '../physics';
import type { Field, FieldName, PhaseTiming, ProfileResult, RenderView, SimStats, Solver } from '../types';
import { KERNELS, RENDER_WGSL, STRUCTS, WORKGROUP, declareBindings } from './kernels';
import { AcrylicRenderer } from './acrylic';

interface Level extends LevelSize {
  phi: GPUBuffer; rhs: GPUBuffer; bx: GPUBuffer; by: GPUBuffer;
  uniform: GPUBuffer;
}
interface ReductionStage { w: number; h: number; buf: GPUBuffer; uniform: GPUBuffer | null }

/** A kernel together with the buffers it runs on. */
interface Bound { kernel: string; group: GPUBindGroup }

interface BindGroups {
  sweep: Record<'first' | 'second', Record<'x' | 'y', Bound>>;
  curvature: Bound; curvatureFill: Bound;
  beta: Bound; coarsenBeta: Bound[];
  momentum: Bound[][];
  divergence: Bound;
  correct: Bound[];
  levels: { redZero: Bound; red: Bound; black: Bound; restrict?: Bound; prolong?: Bound; directSolve?: Bound }[];
  copyF: Bound;
  stats: Bound; reduce: Bound[];
}

const STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = () => GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

/** Pack mixed values into a uniform block: plain numbers are stored as i32, f(x) as f32. */
const f = (x: number) => ({ float: x });
function packUniform(values: (number | { float: number })[]): ArrayBuffer {
  const buf = new ArrayBuffer(Math.max(16, Math.ceil(values.length / 4) * 16));
  const ints = new Int32Array(buf), floats = new Float32Array(buf);
  values.forEach((v, i) => { if (typeof v === 'number') ints[i] = v; else floats[i] = v.float; });
  return buf;
}

export class WebGPUSim implements Solver {
  readonly backend = 'webgpu';
  readonly dev: GPUDevice;
  private readonly adapter: GPUAdapter;
  private readonly pipelines: Record<string, GPUComputePipeline> = {};

  p: SimParams = { ...DEFAULTS };
  nx = 0; ny = 0; h = 0; Hs = 0;
  time = 0; steps = 0; dtLast = 0;
  V0 = 0;
  stats: SimStats = { vol1: 0, vol0: 0, ke: 0, umax: 0, over: 0 };

  /** F[0]: current interface, F[1]: after the first sweep, F[2]: after the second (copied back to F[0]) */
  F: GPUBuffer[] = [];
  /** [0]: current velocity, [1]: before projection, [2]: after the first RK stage */
  U: GPUBuffer[] = [];
  V: GPUBuffer[] = [];
  P!: GPUBuffer;
  K!: GPUBuffer; Kraw!: GPUBuffer;
  levels: Level[] = [];
  reduction: ReductionStage[] = [];

  private allBuffers: GPUBuffer[] = [];
  private gridUniform!: GPUBuffer;
  private paramsUniform!: GPUBuffer;
  private variants!: { redZero: GPUBuffer; red: GPUBuffer; black: GPUBuffer; stage: GPUBuffer[] };
  private bg!: BindGroups;
  private dispatchCount = 0;
  /** both momentum components in one dispatch (needs 9 storage buffers per shader stage) */
  private get fuseMomentum(): boolean { return 'momentum' in this.pipelines; }

  private umax = 0;
  private prevUmax = 0;
  private volume0: number | undefined;
  private generation = 0;
  private readBuffers: GPUBuffer[] = [];
  private readBusy = [false, false];
  private nextRead = 0;

  private context: GPUCanvasContext | null = null;
  private format: GPUTextureFormat = 'bgra8unorm';
  private renderPipeline: GPURenderPipeline | null = null;
  private viewUniform: GPUBuffer | null = null;
  private renderBindGroup: GPUBindGroup | null = null;
  private acrylic: AcrylicRenderer | null = null;

  /** Creates the device, and configures the canvas for drawing if one is given. */
  static async create(opts: Partial<SimParams> = {}, canvas: HTMLCanvasElement | null = null): Promise<WebGPUSim> {
    if (!navigator.gpu) throw new Error('WebGPU not available');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no WebGPU adapter');
    // fused kernels may bind up to 9 storage buffers; ask for that where the adapter has it
    const maxStorage = Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 10);
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: maxStorage } });
    const sim = new WebGPUSim(device, adapter);
    if (canvas) {
      sim.context = canvas.getContext('webgpu');
      if (!sim.context) throw new Error('no WebGPU canvas context');
      sim.format = navigator.gpu.getPreferredCanvasFormat();
      sim.context.configure({ device, format: sim.format, alphaMode: 'opaque' });
    }
    sim.reset(opts);
    return sim;
  }

  private constructor(device: GPUDevice, adapter: GPUAdapter) {
    this.dev = device;
    this.adapter = adapter;
    const storageLimit = device.limits.maxStorageBuffersPerShaderStage;
    for (const name in KERNELS) {
      const storage = KERNELS[name].bindings.filter(([, kind]) => /^(read|write)/.test(kind)).length;
      if (storage > storageLimit) continue;   // see fuseMomentum
      const code = STRUCTS + declareBindings(KERNELS[name].bindings) + KERNELS[name].src;
      const module = device.createShaderModule({ code, label: name });
      module.getCompilationInfo().then(info => {
        for (const m of info.messages) if (m.type === 'error') console.error(name, m.lineNum, m.message);
      });
      this.pipelines[name] = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: name });
    }
  }

  private buffer(floats: number, usage = STORAGE()): GPUBuffer {
    const b = this.dev.createBuffer({ size: Math.max(16, Math.ceil(floats * 4 / 16) * 16), usage });
    this.allBuffers.push(b);
    return b;
  }
  private uniform(values: (number | { float: number })[]): GPUBuffer {
    const data = packUniform(values), b = this.buffer(data.byteLength / 4, UNIFORM());
    this.dev.queue.writeBuffer(b, 0, data);
    return b;
  }

  reset(opts: Partial<SimParams> = {}): void {
    this.p = { ...DEFAULTS, ...this.p, ...opts };
    const p = this.p;
    for (const b of this.allBuffers) b.destroy();
    this.allBuffers = [];
    Object.assign(this, gridLayout(p));
    const { nx, ny, h } = this, B = (n: number) => this.buffer(n);

    this.F = [B(nx * ny), B(nx * ny), B(nx * ny)];
    this.U = [B((nx + 1) * ny), B((nx + 1) * ny), B((nx + 1) * ny)];
    this.V = [B(nx * (ny + 1)), B(nx * (ny + 1)), B(nx * (ny + 1))];
    this.K = B(nx * ny * 4); this.Kraw = B(nx * ny * 4);
    this.P = B(nx * ny);
    const sizes = multigridLevels(nx, ny, h, Math.min(p.coarseCells, SMALL_SOLVE_CELLS));
    this.levels = sizes.map((L, l) => {
      const C = sizes[l + 1] ?? L;
      return {
        ...L, phi: B(L.w * L.h), rhs: B(L.w * L.h), bx: B((L.w + 1) * L.h), by: B(L.w * (L.h + 1)),
        uniform: this.uniform([L.w, L.h, C.w, C.h, f(L.hl), f(0), f(sorOmega(L.w, L.h)), f(0)]),
      };
    });
    const chain = reductionChain(nx, ny);
    this.reduction = chain.map((s, i) => ({
      ...s, buf: B(s.w * s.h * 4), uniform: i ? this.uniform([s.w, s.h, chain[i - 1].w, chain[i - 1].h]) : null,
    }));
    this.readBuffers = [0, 1].map(() => this.buffer(4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
    this.readBusy = [false, false]; this.nextRead = 0;

    this.gridUniform = this.uniform([nx, ny, f(h), f(0), f(p.L / 2), f(p.pivotY * this.Hs), f(0), f(0)]);
    this.paramsUniform = this.buffer(24, UNIFORM());
    const variant = (color: number, zeroGuess: number, stage: number) => this.uniform([color, zeroGuess, stage, 0]);
    this.variants = {
      redZero: variant(0, 1, 0), red: variant(0, 0, 0), black: variant(1, 0, 0),
      stage: [variant(0, 0, 0), variant(0, 0, 1)],
    };

    const F0 = initialVolumeFraction(p, nx, ny, h, this.Hs);
    this.dev.queue.writeBuffer(this.F[0], 0, F0);
    this.V0 = F0.reduce((a, b) => a + b, 0);
    this.buildBindGroups();
    this.setupRendering();
    this.generation++;
    this.time = 0; this.steps = 0; this.dtLast = 0;
    this.umax = 0; this.prevUmax = 0; this.volume0 = undefined;
    this.stats = { vol1: this.V0, vol0: this.V0, ke: 0, umax: 0, over: 0 };
  }

  private bind(kernel: string, resources: Record<string, GPUBuffer>): Bound {
    const entries = KERNELS[kernel].bindings.map(([name], i) => {
      if (!resources[name]) throw new Error(kernel + ': missing ' + name);
      return { binding: i, resource: { buffer: resources[name] } };
    });
    return { kernel, group: this.dev.createBindGroup({ layout: this.pipelines[kernel].getBindGroupLayout(0), entries }) };
  }

  /** Every dispatch of a step with its buffers, built once per reset. */
  private buildBindGroups(): void {
    const grid = this.gridUniform, params = this.paramsUniform, F = this.F, U = this.U, V = this.V;
    const L0 = this.levels[0], Fnew = F[2];
    // interface: the first sweep reads F[0] and writes F[1], the second reads F[1] and writes F[2]
    const sweep = (axis: 'x' | 'y', Fs: GPUBuffer, Fout: GPUBuffer): Bound =>
      this.bind('advect' + axis.toUpperCase(), { grid, params, Fs, Fstart: F[0], Vel: axis === 'x' ? U[0] : V[0], Fout });
    // stage 1 evaluates at U[0] and writes U[1]; stage 2 evaluates at U[2], with U[0] as the base
    const momentum = (k: number, Ueval: GPUBuffer, Veval: GPUBuffer): Bound[] => {
      const common = { grid, params, variant: this.variants.stage[k], U: Ueval, V: Veval, Fs: Fnew, K: this.K, P: this.P };
      return this.fuseMomentum
        ? [this.bind('momentum', { ...common, Ubase: U[0], Uout: U[1], Vbase: V[0], Vout: V[1] })]
        : [this.bind('momentumU', { ...common, Ubase: U[0], Uout: U[1] }), this.bind('momentumV', { ...common, Vbase: V[0], Vout: V[1] })];
    };
    const R = this.reduction;
    this.bg = {
      sweep: {
        first: { x: sweep('x', F[0], F[1]), y: sweep('y', F[0], F[1]) },
        second: { x: sweep('x', F[1], F[2]), y: sweep('y', F[1], F[2]) },
      },
      curvature: this.bind('curvature', { grid, Fs: Fnew, Kout: this.Kraw }),
      curvatureFill: this.bind('curvatureFill', { grid, Kin: this.Kraw, Kout: this.K }),
      beta: this.bind('beta', { grid, params, Fs: Fnew, BetaX: L0.bx, BetaY: L0.by }),
      coarsenBeta: this.levels.slice(1).map((L, i) =>
        this.bind('coarsenBeta', { lvl: L.uniform, FineX: this.levels[i].bx, FineY: this.levels[i].by, BetaX: L.bx, BetaY: L.by })),
      momentum: [momentum(0, U[0], V[0]), momentum(1, U[2], V[2])],
      divergence: this.bind('divergence', { grid, U: U[1], V: V[1], Rhs: L0.rhs }),
      // stage 1 projects into U[2], stage 2 into U[0]
      correct: [[U[2], V[2]], [U[0], V[0]]].map(([Uout, Vout], k) => this.bind('correct', {
        grid, params, variant: this.variants.stage[k], U: U[1], V: V[1], Phi: L0.phi, Bx: L0.bx, By: L0.by, Uout, Vout, P: this.P })),
      levels: this.levels.map((L, l) => {
        const C = this.levels[l + 1], lvl = L.uniform;
        const smooth = (v: GPUBuffer) => this.bind('smooth', { lvl, variant: v, Phi: L.phi, Rhs: L.rhs, Bx: L.bx, By: L.by });
        return {
          redZero: smooth(this.variants.redZero), red: smooth(this.variants.red), black: smooth(this.variants.black),
          restrict: C && this.bind('restrictResidual', { lvl, Phi: L.phi, Rhs: L.rhs, Bx: L.bx, By: L.by, RhsCoarse: C.rhs }),
          prolong: C && this.bind('prolong', { lvl, Phi: L.phi, Coarse: C.phi }),
          directSolve: !C && L.w * L.h <= SMALL_SOLVE_CELLS
            ? this.bind('smallSolve', { lvl, Phi: L.phi, Rhs: L.rhs, Bx: L.bx, By: L.by }) : undefined,
        };
      }),
      copyF: this.bind('copy', { grid, Src: F[2], Dst: F[0] }),
      stats: this.bind('stats', { grid, params, Fs: F[0], U: U[0], V: V[0], Out: R[0].buf }),
      reduce: R.slice(1).map((S, i) => this.bind('reduce', { red: S.uniform!, In: R[i].buf, Out: S.buf })),
    };
  }

  /** Record one dispatch covering w × h threads. */
  private dispatch(pass: GPUComputePassEncoder, { kernel, group }: Bound, w: number, h: number): void {
    pass.setPipeline(this.pipelines[kernel]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / WORKGROUP), Math.ceil(h / WORKGROUP));
    this.dispatchCount++;
  }

  motion(t: number): TankMotion { return tankMotion(this.p, t); }
  maxStableDt(): number { return stableTimeStep(this.p, this.h, this.umax); }
  advance(T: number, maxSteps = 64): number { return advanceBy(this, T, maxSteps); }

  /** Material constants and the forcing at both RK stages (t and t + dt); layout of struct Params. */
  private writeParams(dt: number): void {
    const p = this.p, a = new Float32Array(24);
    a.set([dt, p.rho1, p.rho2, p.mu1, p.mu2, p.sigma, 0.5 * (p.rho1 + p.rho2), p.noAdvection ? 0 : 1]);
    const stages = [[0, 1, dt, this.time], [0.5, 0.5, 0.5 * dt, this.time + dt]];
    stages.forEach(([wOld, wNew, dtProj, t], k) => {
      const fo = bodyForcing(p, this.Hs, t);
      a.set([wOld, wNew, dtProj, fo.thd, fo.G[0], fo.G[1], fo.thdd, 0], 8 + 8 * k);
    });
    this.dev.queue.writeBuffer(this.paramsUniform, 0, a);
  }

  // ---------- one time step ----------

  private encodeInterface(pass: GPUComputePassEncoder, yFirst: boolean): void {
    const { nx, ny } = this, s = this.bg.sweep;
    const [a, b] = yFirst ? ['y', 'x'] as const : ['x', 'y'] as const;
    this.dispatch(pass, s.first[a], nx, ny);
    this.dispatch(pass, s.second[b], nx, ny);
  }

  private encodeCoefficients(pass: GPUComputePassEncoder): void {
    const { nx, ny } = this, bg = this.bg;
    this.dispatch(pass, bg.beta, nx + 1, ny + 1);
    bg.coarsenBeta.forEach((b, i) => { const L = this.levels[i + 1]; this.dispatch(pass, b, L.w + 1, L.h + 1); });
  }

  /** One complete time step, in the same order as WebGLSim.step(). */
  private encodeStep(pass: GPUComputePassEncoder): void {
    const { nx, ny } = this, bg = this.bg, p = this.p;
    this.encodeInterface(pass, this.steps % 2 === 1);
    this.dispatch(pass, bg.curvature, nx, ny); this.dispatch(pass, bg.curvatureFill, nx, ny);
    this.encodeCoefficients(pass);
    for (let k = 0; k < 2; k++) {
      for (const m of bg.momentum[k]) this.dispatch(pass, m, nx + 1, ny + 1);
      this.dispatch(pass, bg.divergence, nx, ny);
      const cycles = k === 0 ? p.mgCyclesStage1 : p.mgCyclesStage2;
      for (let c = 0; c < cycles; c++) this.encodeVcycle(pass, 0, c === 0);
      this.dispatch(pass, bg.correct[k], nx + 1, ny + 1);
    }
    this.dispatch(pass, bg.copyF, nx, ny);
  }

  private encodeSmooth(pass: GPUComputePassEncoder, l: number, n: number, zeroGuess: boolean): void {
    const L = this.levels[l], b = this.bg.levels[l];
    for (let s = 0; s < n; s++) {
      this.dispatch(pass, zeroGuess && s === 0 ? b.redZero : b.red, L.w, L.h);
      this.dispatch(pass, b.black, L.w, L.h);
    }
  }

  private encodeVcycle(pass: GPUComputePassEncoder, l: number, zeroGuess: boolean): void {
    const L = this.levels[l], b = this.bg.levels[l], p = this.p;
    if (l === this.levels.length - 1) {
      if (b.directSolve) this.dispatch(pass, b.directSolve, 1, 1);   // one workgroup
      else this.encodeSmooth(pass, l, p.coarseSweeps, zeroGuess);
      return;
    }
    this.encodeSmooth(pass, l, p.preSmooth, zeroGuess);
    const C = this.levels[l + 1];
    this.dispatch(pass, b.restrict!, C.w, C.h);
    this.encodeVcycle(pass, l + 1, true);
    this.dispatch(pass, b.prolong!, L.w, L.h);
    this.encodeSmooth(pass, l, p.postSmooth, false);
  }

  step(dt: number): void {
    this.writeParams(dt);
    const enc = this.dev.createCommandEncoder(), pass = enc.beginComputePass();
    this.dispatchCount = 0;
    this.encodeStep(pass);
    pass.end();
    this.dev.queue.submit([enc.finish()]);
    this.time += dt; this.steps++; this.dtLast = dt;
  }

  // ---------- statistics ----------

  private encodeStats(enc: GPUCommandEncoder): GPUBuffer {
    const pass = enc.beginComputePass(), R = this.reduction;
    this.dispatch(pass, this.bg.stats, this.nx, this.ny);
    this.bg.reduce.forEach((b, i) => this.dispatch(pass, b, R[i + 1].w, R[i + 1].h));
    pass.end();
    return R[R.length - 1].buf;
  }

  /** r = [water volume, kinetic energy, max speed, worst out-of-range F] */
  private acceptStats(r: Float32Array): void {
    if (this.volume0 === undefined) this.volume0 = r[0];
    this.umax = 1.15 * Math.max(r[2], this.prevUmax);
    this.prevUmax = r[2];
    this.stats = { vol1: r[0], vol0: this.volume0, ke: r[1], umax: r[2], over: r[3] };
  }

  /** Non-blocking: starts a reduction and readback; the result lands in this.stats a frame or two later. */
  computeStatsAsync(): SimStats {
    const i = this.nextRead;
    if (this.readBusy[i]) return this.stats;
    this.writeParams(this.dtLast);
    const enc = this.dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.encodeStats(enc), 0, this.readBuffers[i], 0, 16);
    this.dev.queue.submit([enc.finish()]);
    this.readBusy[i] = true; this.nextRead ^= 1;
    const buf = this.readBuffers[i], generation = this.generation;
    buf.mapAsync(GPUMapMode.READ).then(() => {
      const r = new Float32Array(buf.getMappedRange().slice(0));
      buf.unmap(); this.readBusy[i] = false;
      if (generation === this.generation) this.acceptStats(r);
    }, () => { this.readBusy[i] = false; });
    return this.stats;
  }

  private async readBuffer(src: GPUBuffer): Promise<Float32Array> {
    const rb = this.dev.createBuffer({ size: src.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.dev.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, rb, 0, src.size);
    this.dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return data;
  }

  async computeStats(): Promise<SimStats> {
    this.writeParams(this.dtLast);
    const enc = this.dev.createCommandEncoder(), last = this.encodeStats(enc);
    this.dev.queue.submit([enc.finish()]);
    this.acceptStats(await this.readBuffer(last));
    return this.stats;
  }

  /** Buffers are padded to 16 bytes, so data may be slightly longer than w·h. */
  async readField(name: FieldName): Promise<Field> {
    const data = await this.readBuffer({ F: this.F[0], U: this.U[0], V: this.V[0], P: this.P, K: this.K }[name]);
    const w = name === 'U' ? this.nx + 1 : this.nx, h = name === 'V' ? this.ny + 1 : this.ny;
    return { data, w, h, rgba: name === 'K' ? data : null };
  }

  // ---------- profiling ----------

  /**
   * Runs each phase n times inside one pass and waits for the GPU. The full-step timing at the
   * end runs real steps, so the simulation advances by 2n steps.
   */
  async profile(n = 20): Promise<ProfileResult> {
    const dev = this.dev, bg = this.bg, { nx, ny } = this;
    const dt = Math.min(this.maxStableDt(), 0.002);
    this.writeParams(dt);
    const time = async (record: (pass: GPUComputePassEncoder) => void): Promise<PhaseTiming> => {
      const go = () => {
        const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
        this.dispatchCount = 0;
        for (let r = 0; r < n; r++) record(pass);
        pass.end();
        dev.queue.submit([enc.finish()]);
      };
      go(); await dev.queue.onSubmittedWorkDone();   // warm-up
      const t0 = performance.now();
      go(); await dev.queue.onSubmittedWorkDone();
      // less the fixed cost of submitting and waiting, which would otherwise dominate small phases
      return { ms: Math.max(0, performance.now() - t0 - overhead) / n, passes: this.dispatchCount / n };
    };
    let overhead = Infinity;   // an empty submission, best of three
    for (let r = 0; r < 3; r++) {
      const enc = dev.createCommandEncoder(); enc.beginComputePass().end();
      const t0 = performance.now(); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone();
      overhead = Math.min(overhead, performance.now() - t0);
    }
    const vof = await time(ps => this.encodeInterface(ps, false));
    const curvature = await time(ps => { this.dispatch(ps, bg.curvature, nx, ny); this.dispatch(ps, bg.curvatureFill, nx, ny); });
    const coefficients = await time(ps => this.encodeCoefficients(ps));
    const momentum = await time(ps => { for (const m of bg.momentum[0]) this.dispatch(ps, m, nx + 1, ny + 1); });
    const vcycle = await time(ps => { this.dispatch(ps, bg.divergence, nx, ny); this.encodeVcycle(ps, 0, true); });
    const correction = await time(ps => this.dispatch(ps, bg.correct[0], nx + 1, ny + 1));
    const smoothPerLevel = [];
    for (let l = 0; l < this.levels.length - 1; l++) {
      const L = this.levels[l];
      smoothPerLevel.push({ level: L.w + 'x' + L.h, msPerSweep: (await time(ps => this.encodeSmooth(ps, l, 1, false))).ms });
    }
    const emptyPassUs = 1000 * (await time(ps => this.dispatch(ps, bg.reduce[bg.reduce.length - 1], 1, 1))).ms;
    const fullGridPassUs = 1000 * (await time(ps => this.dispatch(ps, bg.copyF, nx, ny))).ms;
    const step = await time(ps => this.encodeStep(ps));
    this.time += 2 * n * dt; this.steps += 2 * n;   // warm-up and timed run were real steps
    const info = this.adapter.info;
    return {
      vof, curvature, coefficients, momentum, vcycle, correction, smoothPerLevel, emptyPassUs, fullGridPassUs,
      perStepEstimateMs: step.ms, passesPerStep: step.passes,
      grid: nx + 'x' + ny, dt: this.maxStableDt(),
      renderer: 'WebGPU ' + [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' '),
    };
  }

  // ---------- drawing ----------

  private setupRendering(): void {
    if (!this.context) return;
    if (!this.renderPipeline) {
      const module = this.dev.createShaderModule({ code: RENDER_WGSL });
      this.renderPipeline = this.dev.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
        primitive: { topology: 'triangle-list' },
      });
    }
    this.acrylic ??= new AcrylicRenderer(this.dev, this.format);
    this.acrylic.attach(this.F[0], this.nx, this.ny);
    this.viewUniform = this.buffer(16, UNIFORM());
    this.renderBindGroup = this.dev.createBindGroup({
      layout: this.renderPipeline.getBindGroupLayout(0),
      entries: [this.viewUniform, this.F[0], this.U[0], this.V[0]].map((buffer, i) => ({ binding: i, resource: { buffer } })),
    });
  }

  /** Layout of struct View in RENDER_WGSL. */
  render(o: RenderView): void {
    if (!this.context || !this.renderPipeline) return;
    const p = this.p;
    if (o.look && o.look !== 'classic' && o.mode === 0 && this.acrylic) {
      this.acrylic.draw(this.context.getCurrentTexture().createView(), o, { L: p.L, Hs: this.Hs, h: this.h, pivotY: p.pivotY, time: this.time, tilt: p.rollAmp });
      return;
    }
    this.dev.queue.writeBuffer(this.viewUniform!, 0, packUniform([
      f(o.res[0]), f(o.res[1]), f(o.view[0]), f(o.view[1]), f(o.view[2]), f(o.X), f(o.th), f(o.wall),
      f(p.L), f(this.Hs), f(p.L / 2), f(p.pivotY * this.Hs), this.nx, this.ny, o.mode, 0]));
    const enc = this.dev.createCommandEncoder();
    const rp = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    rp.setPipeline(this.renderPipeline);
    rp.setBindGroup(0, this.renderBindGroup);
    rp.draw(3);
    rp.end();
    this.dev.queue.submit([enc.finish()]);
  }
}
