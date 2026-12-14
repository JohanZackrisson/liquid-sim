// The acrylic look: the traced lamp light behaves physically (dimmer with depth in the dyed water,
// shadowed under a drop), and both engines draw the same picture.
import { expect, it } from 'vitest';
import { ACRYLIC, lightGridSize, WebGLSim, type RenderView } from '../../src/sim';
import { AcrylicRenderer } from '../../src/sim/webgpu/acrylic';
import { engines } from './engines';

const opts = { L: 0.5, H: 0.125, nx: 128 };
const W = 512, H = 192;   // W·4 is a multiple of 256, as a texture-to-buffer copy needs

function view(look: RenderView['look']): RenderView {
  const scale = 0.56 / W;
  return { res: [W, H], view: [-W * scale / 2, -H * scale / 2, scale], X: 0, th: 0.03, mode: 0, wall: 0.004, look, shafts: 0.2 };
}

/** Flat interface at mid height, with a round water drop in the oil above it. */
function scene(nx: number, ny: number): Float32Array<ArrayBuffer> {
  const F = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const drop = Math.hypot(i - nx / 2, j - 0.8 * ny) < ny / 10;
    F[i + j * nx] = j < ny / 2 || drop ? 1 : 0;
  }
  return F;
}

function glSim(): { sim: WebGLSim; gl: WebGL2RenderingContext } {
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true })!;
  const sim = new WebGLSim(gl, opts);
  sim.k.upload(sim.F[0], scene(sim.nx, sim.ny));
  return { sim, gl };
}

it.skipIf(!engines[0].available)('lamp light fades with depth in the dyed water and is shadowed under a drop', () => {
  const { sim } = glSim();
  sim.render(view('acrylic'));
  // the light texture, read through the solver's own helper
  const light = (sim as unknown as { acrylic: { soft: Parameters<typeof sim.k.read>[0] } }).acrylic.soft;
  const rgba = sim.k.read(light), [lw, lh] = lightGridSize(sim.nx, sim.ny);
  const blue = (i: number, j: number) => rgba[4 * (i + j * lw) + 2];
  const rowMean = (j: number, i0: number, i1: number) => { let s = 0; for (let i = i0; i < i1; i++) s += blue(i, j); return s / (i1 - i0); };
  const side = [Math.round(lw * 0.1), Math.round(lw * 0.3)] as const;
  const nearSurface = rowMean(Math.round(lh * 0.45), ...side), deep = rowMean(Math.round(lh * 0.05), ...side);
  expect(nearSurface).toBeGreaterThan(0.2);
  expect(deep).toBeLessThan(nearSurface * 0.9);                       // absorbed by the dye
  expect(deep).toBeGreaterThan(nearSurface * Math.exp(-6.0 * 0.06) * 0.8);  // but not more than Beer-Lambert allows
  const underDrop = rowMean(Math.round(lh * 0.4), Math.round(lw * 0.47), Math.round(lw * 0.53));
  const beside = rowMean(Math.round(lh * 0.4), ...side);
  expect(Math.abs(underDrop - beside)).toBeGreaterThan(0.05 * beside);  // the drop bends the light
  expect(ACRYLIC.rays).toBeGreaterThan(8);

  // the floor rows: light that came out through the base has crossed the dyed water, so it is blue;
  // light piped down inside a side wall has crossed no dye, so it is white and brighter
  const floor = (x: number) => {   // x along the base (m), at the smallest drop below it
    const L = opts.L, m = ACRYLIC.floorMargin * L;
    const i = Math.round((x + m) / (L + 2 * m) * lw - 0.5), k = 4 * (i + lh * lw);
    return { r: rgba[k], b: rgba[k + 2] };
  };
  const under = floor(0.3 * opts.L), wall = floor(-ACRYLIC.wall * opts.L / 2);
  expect(under.b).toBeGreaterThan(0.1);
  expect(under.r).toBeLessThan(0.5 * under.b);
  expect(wall.r).toBeGreaterThan(0.5);
  expect(wall.r).toBeLessThan(1.2);   // about 1.09; without the Fresnel losses at the faces it crosses, 1.28
  expect(wall.r).toBeGreaterThan(0.8 * wall.b);
  expect(wall.r).toBeGreaterThan(3 * under.r);
});

it.skipIf(!engines[0].available)('the step field lets rays skip only liquid the boundary does not pass through', () => {
  const { sim } = glSim();
  sim.render(view('acrylic'));
  const A = (sim as unknown as { acrylic: Record<'Fs' | 'dist' | 'band', Parameters<typeof sim.k.read>[0]> }).acrylic;
  const nx = sim.nx, ny = sim.ny, Fs = sim.k.read(A.Fs), step = sim.k.read(A.dist), band = sim.k.read(A.band);
  const f = (i: number, j: number) => Fs[4 * (Math.min(Math.max(i, 0), nx - 1) + Math.min(Math.max(j, 0), ny - 1) * nx)];
  // cells within half a cell of the boundary (Fs = ½ somewhere in their 3×3 neighbourhood) ...
  const near: boolean[] = [];
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let lo = 1, hi = 0;
    for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { lo = Math.min(lo, f(i + a, j + b)); hi = Math.max(hi, f(i + a, j + b)); }
    near.push(lo <= 0.5 && hi >= 0.5);
  }
  // ... and the Chebyshev distance to the nearest of them, capped at 17, by brute force
  let checked = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let D = 17;
    for (let b = -16; b <= 16; b++) for (let a = -16; a <= 16; a++) {
      const x = i + a, y = j + b;
      if (x >= 0 && y >= 0 && x < nx && y < ny && near[x + y * nx]) D = Math.min(D, Math.max(Math.abs(a), Math.abs(b)));
    }
    const k = 4 * (i + j * nx);
    expect(step[k], `cell ${i},${j}`).toBe(D);
    expect([step[k + 1], step[k + 2]]).toEqual([band[4 * i], band[4 * i + 1]]);
    if (D > 1) checked++;
  }
  expect(checked).toBeGreaterThan(nx * ny / 2);   // most of the tank is clear liquid
});

it.skipIf(!engines.every(e => e.available))('WebGL2 and WebGPU draw the same acrylic picture', async () => {
  for (const look of ['acrylic', 'acrylic-dark'] as const) {
    const { sim, gl } = glSim();
    sim.render(view(look));
    const a = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, a);

    const gpu = await engines[1].make(opts) as import('../../src/sim').WebGPUSim;
    const dev = gpu.dev;
    dev.queue.writeBuffer(gpu.F[0], 0, scene(gpu.nx, gpu.ny));
    const r = new AcrylicRenderer(dev, 'rgba8unorm');
    r.attach(gpu.F[0], gpu.nx, gpu.ny);
    const tex = dev.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    r.draw(tex.createView(), view(look), { L: gpu.p.L, Hs: gpu.Hs, h: gpu.h, pivotY: gpu.p.pivotY, time: 0, tilt: gpu.p.rollAmp });
    const rb = dev.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: W * 4 }, [W, H]);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const b = new Uint8Array(rb.getMappedRange().slice(0));

    let sum = 0, lit = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) {
      const va = a[((H - 1 - y) * W + x) * 4 + c], vb = b[(y * W + x) * 4 + c];   // GL rows are bottom-up
      sum += Math.abs(va - vb);
      if (c === 2 && va > 60) lit++;
    }
    expect(lit, look + ': picture is not blank').toBeGreaterThan(W * H * 0.05);
    expect(sum / (W * H * 3), look).toBeLessThan(1.0);   // mean difference in 8-bit levels
  }
});
