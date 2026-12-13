// The two solvers, created the same way, so every GPU test can run on both.
import { WebGLSim, WebGPUSim, type SimParams, type Solver, type FieldName } from '../../src/sim';

export interface Engine {
  name: string;
  available: boolean;
  make(opts: Partial<SimParams>): Promise<Solver>;
}

// VITE_DT_LIMITS="0.5,1.41" runs every GPU test with those time-step limits (CFL number,
// capillary factor) unless the test sets its own
const limits = (import.meta.env.VITE_DT_LIMITS as string | undefined)?.split(',').map(Number);
const withLimits = (opts: Partial<SimParams>): Partial<SimParams> =>
  limits ? { cfl: limits[0], capf: limits[1] ?? 1, ...opts } : opts;

export const engines: Engine[] = [
  {
    name: 'WebGL2',
    available: !!document.createElement('canvas').getContext('webgl2'),
    async make(opts) {
      const gl = document.createElement('canvas').getContext('webgl2');
      if (!gl) throw new Error('no WebGL2');
      return new WebGLSim(gl, withLimits(opts));
    },
  },
  {
    name: 'WebGPU',
    available: !!(navigator.gpu && await navigator.gpu.requestAdapter()),
    make: opts => WebGPUSim.create(withLimits(opts)),
  },
];

/** A field as a plain array of exactly w·h values (WebGPU buffers carry padding). */
export async function field(sim: Solver, name: FieldName): Promise<Float32Array> {
  const f = await sim.readField(name);
  return f.data.subarray(0, f.w * f.h);
}

export const maxAbs = (a: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i])); return m; };
export const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m;
};
