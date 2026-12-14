// WGSL and pipelines for the "acrylic" look on WebGPU (see ../acrylic.ts for the method; the GLSL
// twin is ../webgl/acrylic.ts). Fields are storage buffers, row-major (x + y * width).

import { ACRYLIC, floorLevel, lightGridSize } from '../acrylic';
import type { RenderView } from '../types';

const WG = 8;

const AC_STRUCT = `
struct Ac {
  nx: i32, ny: i32, lw: i32, lh: i32,
  h: f32, L: f32, Hs: f32, th: f32,
  time: f32, lampSigma: f32, spread: f32, boost: f32,
  ripple: f32, rays: i32, soften: f32, fill: f32,
  W: f32, floorRows: i32, _a: i32, _b: i32,
  floorRays: i32, floorSpread: f32, floorDepth: f32, floorMargin: f32,
};
`;

// The smoothed volume fraction is a half-float texture, so that the rays can read it through the
// texture unit's bilinear filter (one read instead of four).
const SMOOTH = AC_STRUCT + `
@group(0) @binding(0) var<uniform> ac: Ac;
@group(0) @binding(1) var<storage, read> F: array<f32>;
@group(0) @binding(2) var Fs: texture_storage_2d<rgba16float, write>;
fn Fat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(ac.nx - 1, ac.ny - 1)); return F[q.x + q.y * ac.nx]; }
@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(id.xy);
  if (c.x >= ac.nx || c.y >= ac.ny) { return; }
  var s = 0.0; var ws = 0.0;
  for (var j = -2; j <= 2; j++) { for (var i = -2; i <= 2; i++) {
    let w = exp(-f32(i * i + j * j) / 2.0);
    s += w * Fat(c + vec2i(i, j)); ws += w;
  } }
  textureStore(Fs, c, vec4f(s / ws, 0.0, 0.0, 1.0));
}`;

const COLUMNS = AC_STRUCT + `
@group(0) @binding(0) var<uniform> ac: Ac;
@group(0) @binding(1) var Fs: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> band: array<vec2f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i0 = i32(id.x);
  if (i0 >= ac.nx) { return; }
  var lo = 1e9; var hi = -1e9;
  for (var di = -6; di <= 6; di++) {
    let i = clamp(i0 + di, 0, ac.nx - 1);
    for (var j = 0; j < ac.ny; j++) {
      let f = textureLoad(Fs, vec2i(i, j), 0).r;
      let y = (f32(j) + 0.5) * ac.h;
      if (f < 0.98) { lo = min(lo, y - 2.0 * ac.h); }
      if (f > 0.02) { hi = max(hi, y + 2.0 * ac.h); }
    }
  }
  band[i0] = vec2f(lo, hi);
}`;

// How far a ray can step without meeting the boundary between the liquids (see acDist in
// ../webgl/acrylic.ts): along the rows, then the columns, which also copy in the column's band.
const DIST = AC_STRUCT + `
@group(0) @binding(0) var<uniform> ac: Ac;
@group(0) @binding(1) var Fs: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> rowDist: array<f32>;
@group(0) @binding(3) var<storage, read> band: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> stepInfo: array<vec4f>;
const R = 16;
fn Fat(c: vec2i) -> f32 { return textureLoad(Fs, clamp(c, vec2i(0), vec2i(ac.nx - 1, ac.ny - 1)), 0).r; }
fn column3(x: i32, y: i32) -> vec2f {
  let a = Fat(vec2i(x, y - 1)); let b = Fat(vec2i(x, y)); let c = Fat(vec2i(x, y + 1));
  return vec2f(min(min(a, b), c), max(max(a, b), c));
}
@compute @workgroup_size(${WG}, ${WG})
fn rows(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(id.xy);
  if (c.x >= ac.nx || c.y >= ac.ny) { return; }
  var best = f32(R + 1);
  var a = column3(c.x - R - 1, c.y); var b = column3(c.x - R, c.y);
  for (var k = -R; k <= R; k++) {
    let n = column3(c.x + k + 1, c.y);
    if (min(min(a.x, b.x), n.x) <= 0.5 && max(max(a.y, b.y), n.y) >= 0.5) { best = min(best, f32(abs(k))); }
    a = b; b = n;
  }
  rowDist[c.x + c.y * ac.nx] = best;
}
@compute @workgroup_size(${WG}, ${WG})
fn cols(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(id.xy);
  if (c.x >= ac.nx || c.y >= ac.ny) { return; }
  var best = f32(R + 1);
  for (var k = -R; k <= R; k++) {
    let y = c.y + k;
    if (y < 0 || y >= ac.ny) { continue; }
    best = min(best, max(f32(abs(k)), rowDist[c.x + y * ac.nx]));
  }
  stepInfo[c.x + c.y * ac.nx] = vec4f(best, band[c.x], 0.0);
}`;

const LIGHT = AC_STRUCT + `
@group(0) @binding(0) var<uniform> ac: Ac;
@group(0) @binding(1) var Fs: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var<storage, read> stepInfo: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> lightOut: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> floorTab: array<vec4f>;
const N_WATER = 1.333;
const N_ACRYLIC = 1.49;
const ABSORB = vec3f(40.0, 12.0, 6.0);
// Fs is filtered by the texture unit (a half-float texture, clamped at the edges)
fn Fb(p: vec2f) -> f32 { return textureSampleLevel(Fs, smp, p / (ac.h * vec2f(f32(ac.nx), f32(ac.ny))), 0.0).r; }
// x: how far the ray may step, in cells; yz: the mixing band of the column
fn stepAt(p: vec2f) -> vec4f { let c = clamp(vec2i(p / ac.h), vec2i(0), vec2i(ac.nx - 1, ac.ny - 1)); return stepInfo[c.x + c.y * ac.nx]; }
fn gradF(p: vec2f) -> vec2f { let h = ac.h; return vec2f(Fb(p + vec2f(h, 0.0)) - Fb(p - vec2f(h, 0.0)), Fb(p + vec2f(0.0, h)) - Fb(p - vec2f(0.0, h))); }
fn hash1(n: f32) -> f32 { return fract(sin(n * 127.1) * 43758.5453); }
fn noise1(x: f32) -> f32 { let i = floor(x); let f = fract(x); return mix(hash1(i), hash1(i + 1.0), f * f * (3.0 - 2.0 * f)) * 2.0 - 1.0; }
fn hash2(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.9898, 78.233))) * 43758.5453); }
fn lamp(dir: vec2f) -> f32 { let a = atan2(dir.x, dir.y); return exp(-a * a / (2.0 * ac.lampSigma * ac.lampSigma)); }
fn toLab(v: vec2f) -> vec2f { let c = cos(ac.th); let s = sin(ac.th); return vec2f(c * v.x - s * v.y, s * v.x + c * v.y); }
fn fromUp(a: f32) -> vec2f { let c = cos(ac.th); let s = sin(ac.th); return vec2f(c * sin(a) + s * cos(a), -s * sin(a) + c * cos(a)); }
fn nOil() -> f32 { return N_WATER + ac.boost * (1.47 - N_WATER); }
fn fresnel(si: f32, n1: f32, n2: f32) -> f32 {
  let st = si * n1 / n2;
  if (st >= 1.0) { return 1.0; }
  let ci = sqrt(max(1.0 - si * si, 0.0)); let ct = sqrt(1.0 - st * st);
  let rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct); let rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci);
  return 0.5 * (rs * rs + rp * rp);
}
fn slab(u: f32, n: f32) -> f32 {
  if (abs(u) >= 1.0) { return 0.0; }
  let R1 = fresnel(abs(u) / n, n, N_ACRYLIC); let R2 = fresnel(abs(u) / N_ACRYLIC, N_ACRYLIC, 1.0);
  return (1.0 - R1) * (1.0 - R2) / (1.0 - R1 * R2);
}

// lamp: light from the lamp along this ray; sky: light from a broad, even sky above
struct Ray { lamp: vec3f, sky: vec3f };
fn trace(p0: vec2f, d0: vec2f) -> Ray {
  let no = nOil();
  let h = ac.h; let L = ac.L; let Hs = ac.Hs;
  var lit = vec3f(0.0); var sky = vec3f(0.0);
  var d = d0;
  var p = clamp(p0 + d * h * hash2(p0 + d0), vec2f(1e-5), vec2f(L, Hs) - 1e-5);
  var f0 = Fb(p);
  var water = f0 > 0.5;
  var inWater = 0.0; var T = 1.0; var hits = 0;
  for (var it = 0; it < 150; it++) {
    var S = stepAt(p);
    if (!water && p.y > S.z && d.y > 0.0) {
      let s = (Hs - 1e-6 - p.y) / d.y;
      let x = p.x + d.x * s;
      if (x > 0.0 && x < L) { p = vec2f(x, Hs - 1e-6); f0 = Fb(p); S = stepAt(p); }
    } else if (water && p.y < S.y - h && d.y > 0.0) {
      let s = (S.y - p.y) / d.y;
      let q = p + d * s;
      if (q.x > 0.0 && q.x < L) { inWater += s; p = q; f0 = Fb(p); S = stepAt(p); }
    }
    let ds = max(max(0.5, S.x - 1.0), abs(f0 - 0.5) / (0.45 * (abs(d.x) + abs(d.y)))) * h;
    let q = p + d * ds;
    if (q.x <= 0.0 || q.x >= L || q.y <= 0.0 || q.y >= Hs) {
      var tx = 1e9; var ty = 1e9;
      if (d.x > 0.0) { tx = (L - p.x) / d.x; } else if (d.x < 0.0) { tx = -p.x / d.x; }
      if (d.y > 0.0) { ty = (Hs - p.y) / d.y; } else if (d.y < 0.0) { ty = -p.y / d.y; }
      let side = tx < ty;
      let t = max(min(tx, ty), 0.0);
      if (water) { inWater += t; }
      p += d * t;
      let n = select(no, N_WATER, water);
      let u = n * select(d.x, d.y, side);
      let Tw = slab(u, n);
      if (Tw > 0.0) {
        let co = sqrt(1.0 - u * u);
        let air = select(vec2f(u, sign(d.y) * co), vec2f(sign(d.x) * co, u), side);
        let lab = toLab(air);
        let e = T * Tw * exp(-ABSORB * inWater);
        if (lab.y > 0.0) { lit += e * lamp(lab); sky += e; }
      }
      T *= 1.0 - Tw;
      hits++;
      if (T < 0.1 || hits >= 4) { break; }
      if (side) { d.x = -d.x; } else { d.y = -d.y; }
      p = clamp(p, vec2f(1e-5), vec2f(L, Hs) - 1e-5);
      f0 = Fb(p);
      continue;
    }
    let f1 = Fb(q);
    if (water) { inWater += ds; }
    if ((f0 - 0.5) * (f1 - 0.5) < 0.0) {
      let x = p + d * ds * (0.5 - f0) / (f1 - f0);
      let g = gradF(x);
      if (dot(g, g) > 1e-12) {
        var nrm = normalize(g);
        let tng = vec2f(-nrm.y, nrm.x);
        let t = ac.time;
        let rp = noise1(x.x * 90.0 + t * 1.3) * 0.55 + noise1(x.x * 210.0 - t * 2.1 + 17.0) * 0.3
               + noise1(x.x * 470.0 + t * 3.7 + 41.0) * 0.15;
        nrm = normalize(nrm + tng * ac.ripple * rp);
        let toWater = f1 > f0;
        let n1 = select(N_WATER, no, toWater); let n2 = select(no, N_WATER, toWater);
        let nn = select(-nrm, nrm, dot(d, nrm) < 0.0);
        let r = refract(d, nn, n1 / n2);
        var R0 = (n1 - n2) / (n1 + n2); R0 *= R0;
        let Rf = R0 + (1.0 - R0) * pow(max(1.0 + dot(d, nn), 0.0), 5.0);
        if (dot(r, r) < 1e-6) { d = reflect(d, nn); }
        else { d = normalize(r); T *= 1.0 - Rf; water = toWater; }
        p = x + d * 1e-4;
        f0 = Fb(p);
        continue;
      }
      water = f1 > 0.5;
    }
    p = q; f0 = f1;
  }
  return Ray(lit, sky);
}

fn lampNorm() -> f32 { return (1.0 - ac.fill) * (2.0 * ac.floorSpread) / (2.5066 * ac.lampSigma) * 1.4; }
// the floor table (see floorTableEntry in ../webgl/acrylic.ts): ac.lw points along the base by
// ac.floorRays angles
@compute @workgroup_size(${WG}, ${WG})
fn table(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(id.xy);
  if (c.x >= ac.lw || c.y >= ac.floorRays) { return; }
  let xb = (f32(c.x) + 0.5) / f32(ac.lw) * ac.L;
  let a = ac.floorSpread * ((f32(c.y) + 0.5) / f32(ac.floorRays) * 2.0 - 1.0);
  let dir = fromUp(a);
  var v = vec3f(0.0);
  if (dir.y > 0.05) {
    let u = dir.x;
    let n = select(nOil(), N_WATER, Fb(vec2f(xb, 0.5 * ac.h)) > 0.5);
    let Tb = slab(u, n); let sl = u / n;
    let r = trace(vec2f(xb, 1e-4), vec2f(sl, sqrt(1.0 - sl * sl)));
    v = Tb * (lampNorm() * r.lamp + ac.fill * r.sky);
  }
  floorTab[c.x + c.y * ac.lw] = vec4f(v, 1.0);
}
fn Ftab(c: vec2i) -> vec3f { let q = clamp(c, vec2i(0), vec2i(ac.lw - 1, ac.floorRays - 1)); return floorTab[q.x + q.y * ac.lw].rgb; }
fn floorTableAt(x0: f32, a: f32) -> vec3f {
  let q = vec2f(x0 / ac.L, (a / ac.floorSpread + 1.0) * 0.5) * vec2f(f32(ac.lw), f32(ac.floorRays)) - 0.5;
  let i = vec2i(floor(q)); let f = q - vec2f(i);
  return mix(mix(Ftab(i), Ftab(i + vec2i(1, 0)), f.x), mix(Ftab(i + vec2i(0, 1)), Ftab(i + vec2i(1, 1)), f.x), f.y);
}

fn floorLight(xb: f32, z: f32, jit: f32) -> vec3f {
  let W = ac.W; let L = ac.L;
  let P = vec2f(xb, -W) - z * fromUp(0.0);
  var acc = vec3f(0.0); var cs = 0.0;
  for (var k = 0; k < ac.floorRays; k++) {
    let a = ac.floorSpread * ((f32(k) + jit) / f32(ac.floorRays) * 2.0 - 1.0);
    let dir = fromUp(a);
    let wt = cos(a); cs += wt;
    if (dir.y <= 0.05) { continue; }
    let t = (-W - P.y) / dir.y;
    let u = dir.x; let sa = u / N_ACRYLIC;
    let x0 = P.x + t * dir.x + W * sa / sqrt(1.0 - sa * sa);
    if (x0 > 0.0 && x0 < L) {
      acc += wt * floorTableAt(x0, a);
    } else if (x0 > -W && x0 < L + W) {
      let Ta = slab(u, 1.0); let Tt = Ta * Ta;
      let co = sqrt(1.0 - u * u);
      let l = 0.5 * (lamp(toLab(vec2f(u, co))) + lamp(toLab(vec2f(-u, co))));
      acc += wt * Tt * vec3f(lampNorm() * l + ac.fill);
    }
  }
  return acc / cs;
}

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(id.xy);
  if (c.x >= ac.lw || c.y >= ac.lh + ac.floorRows) { return; }
  let fc = vec2f(c) + 0.5;
  if (c.y >= ac.lh) {
    let fx = fc.x / f32(ac.lw) * (ac.L + 2.0 * ac.floorMargin * ac.L) - ac.floorMargin * ac.L;
    let z = (f32(c.y - ac.lh) + 0.5) / f32(ac.floorRows) * ac.floorDepth * ac.L;
    lightOut[c.x + c.y * ac.lw] = vec4f(floorLight(fx, z, hash2(fc * 3.17)), 1.0);
    return;
  }
  let p = fc / vec2f(f32(ac.lw), f32(ac.lh)) * vec2f(ac.L, ac.Hs);
  let jit = hash2(p * 7.31);
  var acc = vec3f(0.0); var skyAcc = vec3f(0.0);
  for (var k = 0; k < ac.rays; k++) {
    let a = ac.spread * ((f32(k) + jit) / f32(ac.rays) * 2.0 - 1.0);
    let r = trace(p, fromUp(a));
    acc += r.lamp; skyAcc += r.sky;
  }
  let lampLight = acc / f32(ac.rays) * (2.0 * ac.spread) / (2.5066 * ac.lampSigma) * 1.4;
  lightOut[c.x + c.y * ac.lw] = vec4f(mix(lampLight, skyAcc / f32(ac.rays), ac.fill), 1.0);
}`;

const SOFTEN = AC_STRUCT + `
struct Dir { x: i32, y: i32, _a: i32, _b: i32 };
@group(0) @binding(0) var<uniform> ac: Ac;
@group(0) @binding(1) var<uniform> dir: Dir;
@group(0) @binding(2) var<storage, read> src: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4f>;
@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = vec2i(id.xy);
  let rows = ac.lh + ac.floorRows;
  if (c.x >= ac.lw || c.y >= rows) { return; }
  // the tank rows and the floor rows are blurred separately
  let lo = vec2i(0, select(ac.lh, 0, c.y < ac.lh)); let hi = vec2i(ac.lw - 1, select(rows - 1, ac.lh - 1, c.y < ac.lh));
  var s = vec4f(0.0); var ws = 0.0;
  for (var i = -3; i <= 3; i++) {
    let w = exp(-f32(i * i) / (2.0 * ac.soften * ac.soften));
    let q = clamp(c + vec2i(dir.x, dir.y) * i, lo, hi);
    s += w * src[q.x + q.y * ac.lw]; ws += w;
  }
  dst[c.x + c.y * ac.lw] = s / ws;
}`;

const SHADE = `
struct View {
  res: vec2f, origin: vec2f,
  scale: f32, X: f32, th: f32, wall: f32,
  L: f32, Hs: f32, pivot: vec2f,
  nx: i32, ny: i32, lw: i32, lh: i32,
  shafts: f32, scatter: f32, bgMode: i32, floorY: f32,
  floorRows: i32, floorDepth: f32, floorMargin: f32, _pad: f32,
};
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> F: array<f32>;
@group(0) @binding(2) var<storage, read> lightIn: array<vec4f>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(p * 2.0 - 1.0, 0.0, 1.0); }
fn Fat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx - 1, view.ny - 1)); return F[q.x + q.y * view.nx]; }
fn Fb(p: vec2f) -> f32 {
  let h = view.L / f32(view.nx);
  let q = p / h - 0.5; let i = vec2i(floor(q)); let f = q - vec2f(i);
  return mix(mix(Fat(i), Fat(i + vec2i(1, 0)), f.x), mix(Fat(i + vec2i(0, 1)), Fat(i + vec2i(1, 1)), f.x), f.y);
}
fn Lt(c: vec2i) -> vec3f { let q = clamp(c, vec2i(0), vec2i(view.lw - 1, view.lh - 1)); return lightIn[q.x + q.y * view.lw].rgb; }
fn lightAt(p: vec2f) -> vec3f {
  let q = p / vec2f(view.L, view.Hs) * vec2f(f32(view.lw), f32(view.lh)) - 0.5; let i = vec2i(floor(q)); let f = q - vec2f(i);
  return mix(mix(Lt(i), Lt(i + vec2i(1, 0)), f.x), mix(Lt(i + vec2i(0, 1)), Lt(i + vec2i(1, 1)), f.x), f.y);
}
fn Ft(c: vec2i) -> vec3f {
  let q = clamp(c, vec2i(0), vec2i(view.lw - 1, view.floorRows - 1));
  return lightIn[q.x + (q.y + view.lh) * view.lw].rgb;
}
fn floorAt(x: f32, z: f32) -> vec3f {
  let L = view.L;
  let q = vec2f((x + view.floorMargin * L) / (L + 2.0 * view.floorMargin * L) * f32(view.lw), z / (view.floorDepth * L) * f32(view.floorRows)) - 0.5;
  let i = vec2i(floor(q)); let f = q - vec2f(i);
  return mix(mix(Ft(i), Ft(i + vec2i(1, 0)), f.x), mix(Ft(i + vec2i(0, 1)), Ft(i + vec2i(1, 1)), f.x), f.y);
}
fn backdrop(w: vec2f, yv: f32) -> vec3f {
  if (view.bgMode == 0) {
    let e = w / vec2f(1.0, 0.5) / max(view.L, 0.2);
    return mix(vec3f(0.46, 0.47, 0.46), vec3f(0.62, 0.63, 0.62), yv) * (1.0 - 0.25 * dot(e, e));
  }
  return mix(vec3f(0.018, 0.035, 0.06), vec3f(0.03, 0.06, 0.09), yv);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fc = vec2f(pos.x, view.res.y - pos.y);
  let w = view.origin + fc * view.scale;
  let d = w - vec2f(view.X, 0.0);
  let c = cos(view.th); let s = sin(view.th); let px = view.scale;
  let b = vec2f(c * d.x + s * d.y, -s * d.x + c * d.y) + view.pivot;
  let L = view.L; let Hs = view.Hs; let wall = view.wall; let h = L / f32(view.nx);
  let dark = view.bgMode == 1;
  var bg = backdrop(w, fc.y / view.res.y);
  if (w.y < view.floorY) {
    let dd = view.floorY - w.y;
    var fl = bg * select(0.80, 0.55, dark);
    let q = vec2f(c * (w.x - view.X) + s * view.floorY, -s * (w.x - view.X) + c * view.floorY) + view.pivot;
    let xb = q.x - q.y / c * s;
    fl += floorAt(xb, 2.0 * dd) * vec3f(0.45, 0.80, 1.0) * select(0.45, 0.55, dark) * exp(-dd / (0.05 * L));
    bg = mix(bg, fl, smoothstep(0.0, 1.5 * px, dd));
  }
  // computed for every pixel so that fwidth sees uniform control flow
  let f = Fb(b);
  let fw = max(fwidth(f), 1e-4);
  var col = bg;
  if (b.x > -wall && b.x < L + wall && b.y > -wall && b.y < Hs + wall) {
    if (b.y < 0.0 || b.y > Hs || b.x < 0.0 || b.x > L) {
      let t = max(max(-b.y, b.y - Hs), max(-b.x, b.x - L));
      var flux = vec3f(0.92);
      if (b.x >= 0.0 && b.x <= L) { flux = select(lightAt(vec2f(b.x, 1.5 * h)), lightAt(vec2f(b.x, Hs - h)), b.y > Hs); }
      col = bg * 0.94 + flux * vec3f(0.9, 0.95, 1.0) * (0.05 + 0.35 * exp(-(wall - t) / px) + 0.2 * exp(-t / px)) * select(1.0, 0.5, dark);
    } else {
      let a = smoothstep(-0.9, 0.9, (f - 0.5) / fw);
      let I = lightAt(b);
      let Tw = vec3f(0.16, 0.60, 0.95) * (0.95 + 0.08 * b.y / Hs);
      var water = bg * Tw * mix(vec3f(1.0), I, view.shafts) + I * vec3f(0.06, 0.32, 0.75) * view.scatter;
      if (!dark) { water += vec3f(0.01, 0.05, 0.10); }
      let oil = bg * vec3f(0.985, 0.985, 0.975);
      col = mix(oil, water, a);
      let dist = (f - 0.5) / fw; let e = 1.5 * h;
      let g = vec2f(Fb(b + vec2f(e, 0.0)) - Fb(b - vec2f(e, 0.0)), Fb(b + vec2f(0.0, e)) - Fb(b - vec2f(0.0, e)));
      let up = g.y / max(length(g), 1e-6);
      col += vec3f(0.75, 0.92, 1.0) * exp(-(dist - 1.0) * (dist - 1.0) / 0.9) * (0.45 + 0.35 * up) * select(0.8, 0.6, dark);
      col *= 1.0 - 0.18 * exp(-(dist + 1.2) * (dist + 1.2) / 0.8);
      col += vec3f(0.10 * exp(-(Hs - b.y) / (1.5 * px)) + 0.06 * exp(-b.y / (1.5 * px)));
    }
  }
  col = col / (1.0 + 0.15 * col);
  return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 1.15)), 1.0);
}`;

const f = (x: number) => ({ float: x });
function pack(values: (number | { float: number })[]): ArrayBuffer {
  const buf = new ArrayBuffer(Math.ceil(values.length / 4) * 16);
  const ints = new Int32Array(buf), floats = new Float32Array(buf);
  values.forEach((v, i) => { if (typeof v === 'number') ints[i] = v; else floats[i] = v.float; });
  return buf;
}

/** Pipelines are made once per device; buffers and bind groups once per grid (see attach). */
export class AcrylicRenderer {
  private readonly dev: GPUDevice;
  private readonly pipes: Record<'smooth' | 'columns' | 'rows' | 'cols' | 'table' | 'light' | 'soften', GPUComputePipeline>;
  private readonly shade: GPURenderPipeline;
  private readonly sampler: GPUSampler;
  private buffers: (GPUBuffer | GPUTexture)[] = [];
  private groups: Record<'smooth' | 'columns' | 'rows' | 'cols' | 'table' | 'light' | 'softX' | 'softY' | 'shade', GPUBindGroup> | null = null;
  private acUniform: GPUBuffer | null = null;
  private viewUniform: GPUBuffer | null = null;
  private nx = 0; private ny = 0; private lw = 0; private lh = 0;

  constructor(dev: GPUDevice, format: GPUTextureFormat) {
    this.dev = dev;
    const modules: Record<string, GPUShaderModule> = {};
    const compute = (code: string, label: string, entryPoint = 'main') => {
      let module = modules[label];
      if (!module) {
        module = modules[label] = dev.createShaderModule({ code, label });
        module.getCompilationInfo().then(info => {
          for (const m of info.messages) if (m.type === 'error') console.error(label, m.lineNum, m.message);
        });
      }
      return dev.createComputePipeline({ layout: 'auto', compute: { module, entryPoint }, label: label + '.' + entryPoint });
    };
    this.pipes = {
      smooth: compute(SMOOTH, 'acSmooth'), columns: compute(COLUMNS, 'acColumns'),
      rows: compute(DIST, 'acDist', 'rows'), cols: compute(DIST, 'acDist', 'cols'),
      table: compute(LIGHT, 'acLight', 'table'), light: compute(LIGHT, 'acLight'), soften: compute(SOFTEN, 'acSoften'),
    };
    this.sampler = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    const module = dev.createShaderModule({ code: SHADE, label: 'acShade' });
    this.shade = dev.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
  }

  /** (Re)build the buffers for a grid; F is the solver's current volume-fraction buffer. */
  attach(F: GPUBuffer, nx: number, ny: number): void {
    this.destroy();
    const dev = this.dev, S = GPUBufferUsage.STORAGE, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const [lw, lh] = lightGridSize(nx, ny);
    Object.assign(this, { nx, ny, lw, lh });
    const buf = (bytes: number, usage: number) => { const b = dev.createBuffer({ size: Math.max(16, bytes), usage }); this.buffers.push(b); return b; };
    const Fs = dev.createTexture({ size: [nx, ny], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    this.buffers.push(Fs);
    const band = buf(nx * 8, S), rowDist = buf(nx * ny * 4, S), stepInfo = buf(nx * ny * 16, S), floorTab = buf(lw * ACRYLIC.floorRays * 16, S);
    const rows = lh + ACRYLIC.floorRows, light = buf(lw * rows * 16, S), tmp = buf(lw * rows * 16, S), soft = buf(lw * rows * 16, S);
    this.acUniform = buf(96, U);
    this.viewUniform = buf(96, U);
    const dirX = buf(16, U), dirY = buf(16, U);
    dev.queue.writeBuffer(dirX, 0, new Int32Array([1, 0, 0, 0]));
    dev.queue.writeBuffer(dirY, 0, new Int32Array([0, 1, 0, 0]));
    // entries by binding; null for one the entry point does not use
    const group = (pipe: GPUComputePipeline | GPURenderPipeline, list: (GPUBuffer | GPUTexture | GPUSampler | null)[]) => dev.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: list.flatMap((r, binding) => r === null ? [] : [{
        binding, resource: r instanceof GPUBuffer ? { buffer: r } : r instanceof GPUTexture ? r.createView() : r,
      }]),
    });
    const ac = this.acUniform, smp = this.sampler;
    this.groups = {
      smooth: group(this.pipes.smooth, [ac, F, Fs]),
      columns: group(this.pipes.columns, [ac, Fs, band]),
      rows: group(this.pipes.rows, [ac, Fs, rowDist]),
      cols: group(this.pipes.cols, [ac, null, rowDist, band, stepInfo]),
      table: group(this.pipes.table, [ac, Fs, smp, stepInfo, null, floorTab]),
      light: group(this.pipes.light, [ac, Fs, smp, stepInfo, light, floorTab]),
      softX: group(this.pipes.soften, [ac, dirX, light, tmp]),
      softY: group(this.pipes.soften, [ac, dirY, tmp, soft]),
      shade: group(this.shade, [this.viewUniform, F, soft]),
    };
  }

  destroy(): void {
    for (const b of this.buffers) b.destroy();
    this.buffers = []; this.groups = null;
  }

  /** Record the lighting passes and the drawing into one command buffer and submit it. */
  draw(target: GPUTextureView, o: RenderView, g: { L: number; Hs: number; h: number; pivotY: number; time: number; tilt: number }): void {
    if (!this.groups) return;
    const dev = this.dev, dark = o.look === 'acrylic-dark';
    dev.queue.writeBuffer(this.acUniform!, 0, pack([
      this.nx, this.ny, this.lw, this.lh,
      f(g.h), f(g.L), f(g.Hs), f(o.th),
      f(g.time), f(ACRYLIC.lampSigma), f(ACRYLIC.spread), f(ACRYLIC.refractionBoost),
      f(ACRYLIC.ripple), ACRYLIC.rays, f(ACRYLIC.soften), f(ACRYLIC.fill),
      f(ACRYLIC.wall * g.L), ACRYLIC.floorRows, 0, 0,
      ACRYLIC.floorRays, f(ACRYLIC.floorSpread), f(ACRYLIC.floorDepth), f(ACRYLIC.floorMargin)]));
    dev.queue.writeBuffer(this.viewUniform!, 0, pack([
      f(o.res[0]), f(o.res[1]), f(o.view[0]), f(o.view[1]),
      f(o.view[2]), f(o.X), f(o.th), f(Math.max(ACRYLIC.wall * g.L, 3 * o.view[2])),
      f(g.L), f(g.Hs), f(g.L / 2), f(g.pivotY * g.Hs),
      this.nx, this.ny, this.lw, this.lh,
      f((o.shafts ?? 0.2) * (dark ? 2 : 1)), f(dark ? ACRYLIC.scatter.dark : ACRYLIC.scatter.light), dark ? 1 : 0, f(floorLevel(g.L, g.Hs, g.pivotY, g.tilt, o.view[2])),
      ACRYLIC.floorRows, f(ACRYLIC.floorDepth), f(ACRYLIC.floorMargin), f(0)]));
    const enc = dev.createCommandEncoder();
    const cp = enc.beginComputePass();
    const run = (pipe: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1) => {
      cp.setPipeline(pipe); cp.setBindGroup(0, group); cp.dispatchWorkgroups(x, y);
    };
    const G = this.groups, wl = Math.ceil(this.lw / WG), hl = Math.ceil((this.lh + ACRYLIC.floorRows) / WG);
    run(this.pipes.smooth, G.smooth, Math.ceil(this.nx / WG), Math.ceil(this.ny / WG));
    run(this.pipes.columns, G.columns, Math.ceil(this.nx / 64));
    run(this.pipes.rows, G.rows, Math.ceil(this.nx / WG), Math.ceil(this.ny / WG));
    run(this.pipes.cols, G.cols, Math.ceil(this.nx / WG), Math.ceil(this.ny / WG));
    run(this.pipes.table, G.table, wl, Math.ceil(ACRYLIC.floorRays / WG));
    run(this.pipes.light, G.light, wl, hl);
    run(this.pipes.soften, G.softX, wl, hl);
    run(this.pipes.soften, G.softY, wl, hl);
    cp.end();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    rp.setPipeline(this.shade);
    rp.setBindGroup(0, G.shade);
    rp.draw(3);
    rp.end();
    dev.queue.submit([enc.finish()]);
  }
}
