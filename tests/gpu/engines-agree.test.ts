// WebGL2 and WebGPU implement the same arithmetic in the same order, except on the coarsest
// multigrid level: WebGPU stops at a larger level and solves it in one workgroup. Both solve the
// pressure equation to well below the tolerance here, so the fields may only differ by that, and
// the pressure also by a constant (only its gradient matters).
import { expect, it } from 'vitest';
import { engines, field, maxAbs, maxDiff } from './engines';

const withoutMean = (x: Float32Array) => { const m = x.reduce((s, v) => s + v, 0) / x.length; return x.map(v => v - m); };

it.skipIf(!engines.every(e => e.available))('WebGL2 and WebGPU give the same fields', async () => {
  const opts = { L: 0.5, H: 0.125, nx: 128, rollAmp: 4, period: 3, initTilt: 6 };
  const [gl, gpu] = await Promise.all(engines.map(e => e.make(opts)));
  for (let k = 0; k < 300; k++) { gl.step(0.002); gpu.step(0.002); }
  for (const name of ['F', 'U', 'V', 'P'] as const) {
    let a = await field(gl, name), b = await field(gpu, name);
    if (name === 'P') { a = withoutMean(a); b = withoutMean(b); }
    expect(maxDiff(a, b) / maxAbs(a), name).toBeLessThan(1e-4);
  }
});
