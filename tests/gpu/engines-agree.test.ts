// WebGL2 and WebGPU implement the same arithmetic in the same order, so their results may only
// differ by float rounding.
import { expect, it } from 'vitest';
import { engines, field, maxAbs, maxDiff } from './engines';

it.skipIf(!engines.every(e => e.available))('WebGL2 and WebGPU give the same fields', async () => {
  const opts = { L: 0.5, H: 0.125, nx: 128, rollAmp: 4, period: 3, initTilt: 6 };
  const [gl, gpu] = await Promise.all(engines.map(e => e.make(opts)));
  for (let k = 0; k < 300; k++) { gl.step(0.002); gpu.step(0.002); }
  for (const name of ['F', 'U', 'V', 'P'] as const) {
    const a = await field(gl, name), b = await field(gpu, name);
    expect(maxDiff(a, b) / maxAbs(a), name).toBeLessThan(1e-4);
  }
});
