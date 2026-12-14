// Timing of the acrylic look on a complex scene (rolled-up billows and many drops), per pass on
// WebGL2 and in total on WebGPU. Skipped unless VITE_ACRYLIC_BENCH is set:
//   VITE_ACRYLIC_BENCH=1 npx vitest run --project gpu tests/gpu/acrylic-bench.test.ts
// VITE_ACRYLIC_BENCH=save writes the pictures to .bench/ as the reference that later runs
// are compared with (mean and largest difference in 8-bit levels), and as PNGs to look at; other
// runs write theirs to .bench/new/ and the timings to .bench/log.txt. VITE_ACRYLIC_BENCH_ENGINE=gl or
// gpu runs one engine, VITE_ACRYLIC_BENCH_QUICK=1 one look and one repetition (WebGL2).
import { expect, it } from 'vitest';
import { commands } from 'vitest/browser';
import { WebGLSim, type RenderView, type WebGPUSim } from '../../src/sim';
import { AcrylicRenderer } from '../../src/sim/webgpu/acrylic';
import { engines } from './engines';

const mode = import.meta.env.VITE_ACRYLIC_BENCH as string | undefined;
const nx = Number(import.meta.env.VITE_ACRYLIC_BENCH_NX ?? 512);
const only = import.meta.env.VITE_ACRYLIC_BENCH_ENGINE as string | undefined;   // 'gl' or 'gpu'
const opts = { L: 1.0, H: 0.25, nx };
const W = 1024, H = 320;
const lines: string[] = [];
const log = async (line: string) => { lines.push(line); await commands.writeFile('./.bench/log.txt', lines.join('\n') + '\n'); };

function view(look: RenderView['look']): RenderView {
  const scale = 1.12 / W;
  return { res: [W, H], view: [-W * scale / 2, -H * scale / 2, scale], X: 0, th: 0.04, mode: 0, wall: 0.004, look, shafts: 0.2 };
}

/** Rolled-up billows along a wavy interface, with drops of each liquid in the other (4×4 supersampled). */
export function complexScene(nx: number, ny: number): Float32Array<ArrayBuffer> {
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const rolls = Array.from({ length: 7 }, (_, k) => ({ x: (k + 0.5 + 0.3 * (rnd() - 0.5)) / 7 * nx, y: ny * (0.45 + 0.1 * rnd()), r: ny * (0.1 + 0.08 * rnd()), turn: 5 + 4 * rnd() }));
  const drops = Array.from({ length: 90 }, () => ({ x: rnd() * nx, y: ny * (0.15 + 0.7 * rnd()), r: 0.8 + 5 * rnd() ** 2 }));
  const inside = (x: number, y: number) => {
    for (const d of drops) if ((x - d.x) ** 2 + (y - d.y) ** 2 < d.r * d.r) return y > ny / 2;   // drop of the other liquid
    let u = x, v = y;
    for (const r of rolls) {
      const dx = u - r.x, dy = v - r.y, q = Math.exp(-(dx * dx + dy * dy) / (r.r * r.r)), a = r.turn * q;
      u = r.x + Math.cos(a) * dx - Math.sin(a) * dy; v = r.y + Math.sin(a) * dx + Math.cos(a) * dy;
    }
    return v < ny * (0.5 + 0.08 * Math.sin(u / nx * 2 * Math.PI * 3) + 0.03 * Math.sin(u / nx * 2 * Math.PI * 11));
  };
  const F = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let s = 0;
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) s += inside(i + (a + 0.5) / 4, j + (b + 0.5) / 4) ? 1 : 0;
    F[i + j * nx] = s / 16;
  }
  return F;
}

async function save(name: string, canvas: HTMLCanvasElement, rgba: Uint8Array) {
  const png = canvas.toDataURL('image/png').split(',')[1];
  await commands.writeFile(`./.bench/${mode === 'save' ? '' : 'new/'}${name}.png`, png, { encoding: 'base64' });
  if (mode !== 'save') return;
  let bin = ''; for (let i = 0; i < rgba.length; i += 0x8000) bin += String.fromCharCode(...rgba.subarray(i, i + 0x8000));
  await commands.writeFile(`./.bench/${name}.rgba`, btoa(bin), { encoding: 'base64' });
}

async function compare(name: string, rgba: Uint8Array) {
  if (mode === 'save') return;
  let ref: string;
  try { ref = await commands.readFile(`./.bench/${name}.rgba`, { encoding: 'base64' }) as string; } catch { return; }
  const bin = atob(ref);
  let sum = 0, max = 0, over4 = 0;
  for (let i = 0; i < rgba.length; i++) {
    if ((i & 3) === 3) continue;
    const d = Math.abs(rgba[i] - bin.charCodeAt(i)); sum += d; max = Math.max(max, d); if (d > 4) over4++;
  }
  await log(`${name}: vs reference mean ${(sum / (rgba.length * 0.75)).toFixed(3)}, max ${max}, >4 levels ${(100 * over4 / (rgba.length * 0.75)).toFixed(2)}%`);
}

it.skipIf(!mode || only === 'gpu' || !engines[0].available)('acrylic timing, WebGL2', async () => {
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true })!;
  const sim = new WebGLSim(gl, opts);
  sim.k.upload(sim.F[0], complexScene(sim.nx, sim.ny));
  const px = new Uint8Array(4);
  const sync = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };
  for (const look of (import.meta.env.VITE_ACRYLIC_BENCH_QUICK ? ['acrylic'] : ['acrylic', 'acrylic-dark']) as RenderView['look'][]) {
    sim.render(view(look)); sync();
    const per: Record<string, number> = {};
    const k = sim.k as unknown as { run: (n: string, t: unknown, u: unknown) => void };
    const run0 = k.run.bind(k);
    k.run = (n, t, u) => { sync(); const t0 = performance.now(); run0(n, t, u); sync(); const key = n + ((u as { tableMode?: number }).tableMode === 1 ? ':floor' : ''); per[key] = (per[key] ?? 0) + performance.now() - t0; };
    const reps = import.meta.env.VITE_ACRYLIC_BENCH_QUICK ? 1 : 2;
    for (let r = 0; r < reps; r++) sim.render(view(look));
    k.run = run0;
    sync();
    const t0 = performance.now();
    for (let r = 0; r < reps; r++) sim.render(view(look));
    sync();
    const total = (performance.now() - t0) / reps;
    await log(`WebGL2 ${look} ${sim.nx}x${sim.ny}: ${total.toFixed(1)} ms/frame; ` + Object.entries(per).map(([n, t]) => `${n} ${(t / reps).toFixed(1)}`).join(', '));
    const rgba = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    await save('gl-' + look, canvas, rgba);
    await compare('gl-' + look, rgba);
  }
  expect(true).toBe(true);
});

it.skipIf(!mode || only === 'gl' || !engines[1].available)('acrylic timing, WebGPU', async () => {
  const gpu = await engines[1].make(opts) as WebGPUSim;
  const dev = gpu.dev;
  dev.queue.writeBuffer(gpu.F[0], 0, complexScene(gpu.nx, gpu.ny));
  const r = new AcrylicRenderer(dev, 'rgba8unorm');
  r.attach(gpu.F[0], gpu.nx, gpu.ny);
  const tex = dev.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  for (const look of ['acrylic', 'acrylic-dark'] as const) {
    const draw = () => r.draw(tex.createView(), view(look), { L: gpu.p.L, Hs: gpu.Hs, h: gpu.h, pivotY: gpu.p.pivotY, time: 0, tilt: gpu.p.rollAmp });
    draw(); await dev.queue.onSubmittedWorkDone();
    const reps = 2, t0 = performance.now();
    for (let k = 0; k < reps; k++) draw();
    await dev.queue.onSubmittedWorkDone();
    await log(`WebGPU ${look} ${gpu.nx}x${gpu.ny}: ${((performance.now() - t0) / reps).toFixed(1)} ms/frame`);
    const rb = dev.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: W * 4 }, [W, H]);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const top = new Uint8Array(rb.getMappedRange().slice(0));
    const rgba = new Uint8Array(W * H * 4);   // flipped to GL's bottom-up rows
    for (let y = 0; y < H; y++) rgba.set(top.subarray((H - 1 - y) * W * 4, (H - y) * W * 4), y * W * 4);
    {
      const c = document.createElement('canvas'); c.width = W; c.height = H;
      const img = new ImageData(new Uint8ClampedArray(top), W, H);
      c.getContext('2d')!.putImageData(img, 0, 0);
      await save('gpu-' + look, c, rgba);
    }
    await compare('gpu-' + look, rgba);
  }
  expect(true).toBe(true);
});
