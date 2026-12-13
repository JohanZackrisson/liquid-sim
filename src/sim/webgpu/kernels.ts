// WGSL compute kernels of the WebGPU solver, plus the drawing shader. Each kernel lists its
// bindings as [name, kind]; the solver creates bind groups from the same lists by name.

import { SMALL_SOLVE_CELLS } from '../physics';

type Axis = 'x' | 'y';
export type BindingKind = 'grid' | 'params' | 'level' | 'reduce' | 'variant' | 'read' | 'write' | 'read4' | 'write4';
export type Binding = [name: string, kind: BindingKind];
export interface Kernel { bindings: Binding[]; src: string }

export const WORKGROUP = 8;   // 8×8 invocations per workgroup

// ======================================================================================
// WGSL kernels
// ======================================================================================

// Uniform blocks. The host writes them with the same layouts (see reset() and writeParams()).
export const STRUCTS = `
struct Grid { nx: i32, ny: i32, h: f32, _pad: f32, pivot: vec2f, _pad2: vec2f };
struct Stage {                // one Runge–Kutta stage, see the momentum kernels
  wOld: f32, wNew: f32, dtProj: f32, omega: f32,
  gEff: vec2f, alpha: f32, _pad: f32,
};
struct Params {               // rewritten before every step
  dt: f32, rho1: f32, rho2: f32, mu1: f32,
  mu2: f32, sigma: f32, rho0: f32, advect: f32,
  stage: array<Stage, 2>,
};
struct Level { nx: i32, ny: i32, coarseNx: i32, coarseNy: i32, h: f32, _pad: f32, sorOmega: f32, _pad2: f32 };
struct Reduce { nx: i32, ny: i32, inNx: i32, inNy: i32 };
struct Variant { color: i32, zeroGuess: i32, stage: i32, _pad: i32 };   // selects what a shared kernel does
`;

// Binding declarations from a list of [name, kind]; bindings are numbered in list order.
const BINDING_TYPES: Record<BindingKind, string> = {
  grid: 'var<uniform> {n}: Grid', params: 'var<uniform> {n}: Params', level: 'var<uniform> {n}: Level',
  reduce: 'var<uniform> {n}: Reduce', variant: 'var<uniform> {n}: Variant',
  read: 'var<storage, read> {n}: array<f32>', write: 'var<storage, read_write> {n}: array<f32>',
  read4: 'var<storage, read> {n}: array<vec4f>', write4: 'var<storage, read_write> {n}: array<vec4f>',
};
export const declareBindings = (list: Binding[]) =>
  list.map(([name, kind], i) => `@group(0) @binding(${i}) ${BINDING_TYPES[kind].replace('{n}', name)};`).join('\n');

// Entry point over the main grid (nx, ny, h in scope) ...
const onGrid = (body: string) => `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  let nx = grid.nx; let ny = grid.ny; let h = grid.h;
  ${body}
}`;
// ... and over one multigrid level (w, hh, hl in scope)
const onLevel = (body: string) => `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  let w = lvl.nx; let hh = lvl.ny; let hl = lvl.h;
  ${body}
}`;

// Several bodies written for onGrid / onLevel run by one dispatch: each becomes a function of the
// cell, so its early returns only end its own part. Dispatch over the largest of their ranges.
const fusedOnGrid = (bodies: string[]) => bodies.map((b, i) => `
fn part${i}(c: vec2i) {
  let nx = grid.nx; let ny = grid.ny; let h = grid.h;
  ${b}
}`).join('') + `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  ${bodies.map((_, i) => `part${i}(c);`).join(' ')}
}`;
const fusedOnLevel = (bodies: string[]) => bodies.map((b, i) => `
fn part${i}(c: vec2i) {
  let w = lvl.nx; let hh = lvl.ny; let hl = lvl.h;
  ${b}
}`).join('') + `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  ${bodies.map((_, i) => `part${i}(c);`).join(' ')}
}`;

// water fraction with cells outside the grid clamped to the nearest edge (reads buffer Fs)
const CELL_AT = `
fn cellAt(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(grid.nx - 1, grid.ny - 1)); return Fs[q.x + q.y * grid.nx]; }
`;

const PLIC = `
fn cutVolume(m1: f32, m2: f32, a: f32) -> f32 {
  if (a <= 0.0) { return 0.0; }
  if (a >= 1.0) { return 1.0; }
  let mn = min(m1, m2); let mx = max(m1, m2);
  if (a < mn) { return a * a / (2.0 * mn * mx); }
  if (a <= mx) { return (a - 0.5 * mn) / mx; }
  let b = 1.0 - a; return 1.0 - b * b / (2.0 * mn * mx);
}
fn lineConstant(m1: f32, m2: f32, V0: f32) -> f32 {
  let V = clamp(V0, 0.0, 1.0);
  let mn = min(m1, m2); let mx = max(m1, m2);
  let V1 = 0.5 * mn / mx;
  if (V < V1) { return sqrt(2.0 * mn * mx * V); }
  if (V <= 1.0 - V1) { return V * mx + 0.5 * mn; }
  return 1.0 - sqrt(2.0 * mn * mx * (1.0 - V));
}
fn ff(c: vec2i, a: i32, b: i32) -> f32 { return cellAt(c + vec2i(a, b)); }
fn interfaceNormal(c: vec2i) -> vec2f {
  let gx = (ff(c,1,1) + 2.0*ff(c,1,0) + ff(c,1,-1)) - (ff(c,-1,1) + 2.0*ff(c,-1,0) + ff(c,-1,-1));
  let gy = (ff(c,1,1) + 2.0*ff(c,0,1) + ff(c,-1,1)) - (ff(c,1,-1) + 2.0*ff(c,0,-1) + ff(c,-1,-1));
  var mY = -vec2f(gx, gy);
  let sY = abs(mY.x) + abs(mY.y);
  if (sY < 1e-9) { return vec2f(0.0); }
  mY = mY / sY;
  let hl = ff(c,-1,-1) + ff(c,-1,0) + ff(c,-1,1); let hr = ff(c,1,-1) + ff(c,1,0) + ff(c,1,1);
  var mCy = vec2f(-(hr - hl) * 0.5, select(-1.0, 1.0, mY.y >= 0.0));
  mCy = mCy / (abs(mCy.x) + abs(mCy.y));
  let wb = ff(c,-1,-1) + ff(c,0,-1) + ff(c,1,-1); let wt = ff(c,-1,1) + ff(c,0,1) + ff(c,1,1);
  var mCx = vec2f(select(-1.0, 1.0, mY.x >= 0.0), -(wt - wb) * 0.5);
  mCx = mCx / (abs(mCx.x) + abs(mCx.y));
  let mC = select(mCx, mCy, abs(mCy.y) >= abs(mCx.x));
  let dY = max(abs(mY.x), abs(mY.y)); let dC = max(abs(mC.x), abs(mC.y));
  return select(mC, mY, dY > dC);
}
`;

export const KERNELS: Record<string, Kernel> = {};

// ---------- interface advection ----------
// One directional sweep per dispatch: each cell computes the fluxes through its own two faces
// (every inner face is computed by both its cells, the same way, so the volume stays conserved).
// axis 'x': faces are (nx+1) × ny, velocity U;  axis 'y': nx × (ny+1), velocity V.
const advectKernel = (axis: Axis): Kernel => {
  const X = axis === 'x', along = axis, across = X ? 'y' : 'x';
  return {
    bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['Fstart', 'read'], ['Vel', 'read'], ['Fout', 'write']],
    src: CELL_AT + PLIC + `
// the fraction of a cell's volume carried through face c (the face below / left of cell c)
fn faceFlux(c: vec2i) -> f32 {
  let nx = grid.nx; let ny = grid.ny; let h = grid.h;
  let o = ${X ? 'c.x + c.y * (nx + 1)' : 'c.x + c.y * nx'};
  if (c.${along} == 0 || c.${along} == n${along}) { return 0.0; }
  let dt = params.dt;
  let u = Vel[o];
  let courant = abs(u) * dt / h;
  let up = select(c, c - ${X ? 'vec2i(1, 0)' : 'vec2i(0, 1)'}, u > 0.0);
  let Fup = Fs[up.x + up.y * nx];
  var frac = Fup;
  if (Fup > 1e-6 && Fup < 1.0 - 1e-6 && courant > 0.0) {
    let m = interfaceNormal(up);
    if (any(m != vec2f(0.0))) {
      let a = lineConstant(abs(m.x), abs(m.y), Fup);
      var s0 = select(0.0, 1.0 - courant, u > 0.0);
      if (m.${along} < 0.0) { s0 = 1.0 - s0 - courant; }
      let m1 = abs(m.${along}) * courant; let m2 = abs(m.${across}); let s = m1 + m2;
      frac = cutVolume(m1 / s, m2 / s, (a - abs(m.${along}) * s0) / s);
    }
  }
  return sign(u) * courant * frac;
}
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let dt = params.dt;
  let o = c.x + c.y * nx;
  let cc = select(0.0, 1.0, Fstart[o] > 0.5);
  ${X ? 'let f = c.x + c.y * (nx + 1); let next = f + 1; let e = vec2i(1, 0);'      // faces left and right of the cell
      : 'let f = o; let next = o + nx; let e = vec2i(0, 1);'}                     // faces below and above
  // In full cells the flux difference and the dilation term nearly cancel: combine them first
  // (adding them to F one at a time loses volume to rounding).
  let dF = -(faceFlux(c + e) - faceFlux(c)) + cc * (Vel[next] - Vel[f]) * dt / h;
  Fout[o] = Fs[o] + dF;`),
  };
};
KERNELS.advectX = advectKernel('x');
KERNELS.advectY = advectKernel('y');

// ---------- curvature ----------
KERNELS.curvature = {
  bindings: [['grid', 'grid'], ['Fs', 'read'], ['Kout', 'write4']],
  src: CELL_AT + `
fn Fc(c: vec2i) -> f32 { return clamp(cellAt(c), 0.0, 1.0); }
` + onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  var fmin = 1.0; var fmax = 0.0;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) { let f = Fc(c + vec2i(dx, dy)); fmin = min(fmin, f); fmax = max(fmax, f); } }
  if (fmax - fmin < 1e-4) { Kout[o] = vec4f(0.0); return; }
  let gx = (Fc(c+vec2i(1,1)) + 2.0*Fc(c+vec2i(1,0)) + Fc(c+vec2i(1,-1))) - (Fc(c+vec2i(-1,1)) + 2.0*Fc(c+vec2i(-1,0)) + Fc(c+vec2i(-1,-1)));
  let gy = (Fc(c+vec2i(1,1)) + 2.0*Fc(c+vec2i(0,1)) + Fc(c+vec2i(-1,1))) - (Fc(c+vec2i(1,-1)) + 2.0*Fc(c+vec2i(0,-1)) + Fc(c+vec2i(-1,-1)));
  let vertical = abs(gy) >= abs(gx);
  let ea = select(vec2i(1, 0), vec2i(0, 1), vertical);
  let eb = select(vec2i(0, 1), vec2i(1, 0), vertical);
  let g = select(gx, gy, vertical);
  let lowEnd = select(0.0, 1.0, g < 0.0);
  var hs = array<f32, 3>(0.0, 0.0, 0.0); var ok = true;
  for (var k = -1; k <= 1; k++) {
    var s = 0.0;
    for (var l = -3; l <= 3; l++) { s += Fc(c + k * eb + l * ea); }
    hs[k + 1] = s;
    let fa = Fc(c + k * eb - 3 * ea); let fb = Fc(c + k * eb + 3 * ea);
    if (abs(fa - lowEnd) > 0.02 || abs(fb - (1.0 - lowEnd)) > 0.02) { ok = false; }
  }
  var kappa: f32;
  if (ok) {
    let hp = 0.5 * (hs[2] - hs[0]); let hpp = hs[2] - 2.0 * hs[1] + hs[0];
    kappa = -hpp / (h * pow(1.0 + hp * hp, 1.5));
  } else {
    var nn: array<vec2f, 4>; var q = 0;
    for (var cy = 0; cy <= 1; cy++) { for (var cx = 0; cx <= 1; cx++) {
      let b = c + vec2i(cx - 1, cy - 1);
      let f00 = Fc(b); let f10 = Fc(b + vec2i(1, 0)); let f01 = Fc(b + vec2i(0, 1)); let f11 = Fc(b + vec2i(1, 1));
      let g2 = vec2f((f10 + f11) - (f00 + f01), (f01 + f11) - (f00 + f10));
      nn[q] = g2 / max(length(g2), 1e-8); q++;
    } }
    kappa = -(0.5 * (nn[3].x + nn[1].x - nn[2].x - nn[0].x) + 0.5 * (nn[3].y + nn[2].y - nn[1].y - nn[0].y)) / h;
    kappa = clamp(kappa, -1.0 / h, 1.0 / h);
  }
  Kout[o] = vec4f(kappa, select(0.02, 1.0, ok), select(0.0, 1.0, ok), 0.0);`),
};
KERNELS.curvatureFill = {
  bindings: [['grid', 'grid'], ['Kin', 'read4'], ['Kout', 'write4']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  let k = Kin[o];
  if (k.y == 0.0 || k.z > 0.0) { Kout[o] = k; return; }
  var s = 0.0; var w = 0.0;
  for (var dy = -2; dy <= 2; dy++) { for (var dx = -2; dx <= 2; dx++) {
    let q = clamp(c + vec2i(dx, dy), vec2i(0), vec2i(nx - 1, ny - 1));
    let kk = Kin[q.x + q.y * nx];
    if (kk.z > 0.0) { let ww = 1.0 / f32(1 + dx * dx + dy * dy); s += ww * kk.x; w += ww; }
  } }
  Kout[o] = select(k, vec4f(s / w, 0.5, 0.0, 0.0), w > 0.0);`),
};

// ---------- momentum ----------
const MOMENTUM_COMMON = CELL_AT + `
fn density(F0: f32) -> f32 { let F = clamp(F0, 0.0, 1.0); return F * params.rho1 + (1.0 - F) * params.rho2; }
fn viscosity(F0: f32) -> f32 { let F = clamp(F0, 0.0, 1.0); return F * params.mu1 + (1.0 - F) * params.mu2; }
fn muCell(i: i32, j: i32) -> f32 { return viscosity(cellAt(vec2i(i, j))); }
fn muCorner(i: i32, j: i32) -> f32 { return 4.0 / (1.0 / muCell(i-1, j-1) + 1.0 / muCell(i, j-1) + 1.0 / muCell(i-1, j) + 1.0 / muCell(i, j)); }
fn Ug(i0: i32, j0: i32) -> f32 { var i = i0; var j = j0; var s = 1.0; let nx = grid.nx; let ny = grid.ny;
  if (i < 0) { i = -i; s = -s; } else if (i > nx) { i = 2 * nx - i; s = -s; }
  if (j < 0) { j = -1 - j; s = -s; } else if (j > ny - 1) { j = 2 * ny - 1 - j; s = -s; }
  i = clamp(i, 0, nx); j = clamp(j, 0, ny - 1);
  return s * U[i + j * (nx + 1)]; }
fn Vg(i0: i32, j0: i32) -> f32 { var i = i0; var j = j0; var s = 1.0; let nx = grid.nx; let ny = grid.ny;
  if (j < 0) { j = -j; s = -s; } else if (j > ny) { j = 2 * ny - j; s = -s; }
  if (i < 0) { i = -1 - i; s = -s; } else if (i > nx - 1) { i = 2 * nx - 1 - i; s = -s; }
  i = clamp(i, 0, nx - 1); j = clamp(j, 0, ny);
  return s * V[i + j * nx]; }
fn tauxy(i: i32, j: i32) -> f32 { return muCorner(i, j) * ((Ug(i, j) - Ug(i, j - 1)) + (Vg(i, j) - Vg(i - 1, j))) / grid.h; }
fn upwind3(um2: f32, um1: f32, u0: f32, up1: f32, up2: f32, a: f32) -> f32 {
  return select(a * (-up2 + 6.0 * up1 - 3.0 * u0 - 2.0 * um1) / 6.0, a * (2.0 * up1 + 3.0 * u0 - 6.0 * um1 + um2) / 6.0, a > 0.0);
}
fn faceCurvature(ka: vec4f, kb: vec4f) -> f32 { let w = ka.y + kb.y; return select(0.0, (ka.x * ka.y + kb.x * kb.y) / w, w > 0.0); }
`;
const MOMENTUM_BINDINGS: Binding[] = [['grid', 'grid'], ['params', 'params'], ['variant', 'variant'],
  ['U', 'read'], ['V', 'read'], ['Fs', 'read'], ['K', 'read4'], ['P', 'read']];

const MOMENTUM_U = `
  if (c.x > nx || c.y >= ny) { return; }
  let i = c.x; let j = c.y; let o = i + j * (nx + 1);
  if (i == 0 || i == nx) { Uout[o] = 0.0; return; }
  let S = params.stage[variant.stage];
  let dt = params.dt;
  let u0 = Ug(i, j);
  let vbar = 0.25 * (Vg(i-1, j) + Vg(i, j) + Vg(i-1, j+1) + Vg(i, j+1));
  let adv = (upwind3(Ug(i-2,j), Ug(i-1,j), u0, Ug(i+1,j), Ug(i+2,j), u0) + upwind3(Ug(i,j-2), Ug(i,j-1), u0, Ug(i,j+1), Ug(i,j+2), vbar)) / h;
  let Fl = cellAt(vec2i(i-1, j)); let Fr = cellAt(vec2i(i, j));
  let rho = 0.5 * (density(Fl) + density(Fr));
  let txr = 2.0 * muCell(i, j) * (Ug(i+1, j) - u0) / h; let txl = 2.0 * muCell(i-1, j) * (u0 - Ug(i-1, j)) / h;
  let visc = ((txr - txl) + (tauxy(i, j+1) - tauxy(i, j))) / (h * rho);
  let kf = faceCurvature(K[(i-1) + j * nx], K[i + j * nx]);
  let tension = params.sigma * kf * (Fr - Fl) / (h * rho);
  let r = vec2f(f32(i) * h, (f32(j) + 0.5) * h) - grid.pivot;
  let body = (1.0 - params.rho0 / rho) * S.gEff.x + S.alpha * r.y + S.omega * S.omega * r.x + 2.0 * S.omega * vbar;
  let gradP = (P[i + j * nx] - P[(i-1) + j * nx]) / (h * rho);
  let rhs = -params.advect * adv + visc + tension + body;
  Uout[o] = S.wOld * Ubase[o] + S.wNew * (u0 + dt * rhs) - S.dtProj * gradP;`;
const MOMENTUM_V = `
  if (c.x >= nx || c.y > ny) { return; }
  let i = c.x; let j = c.y; let o = i + j * nx;
  if (j == 0 || j == ny) { Vout[o] = 0.0; return; }
  let S = params.stage[variant.stage];
  let dt = params.dt;
  let v0 = Vg(i, j);
  let ubar = 0.25 * (Ug(i, j-1) + Ug(i+1, j-1) + Ug(i, j) + Ug(i+1, j));
  let adv = (upwind3(Vg(i-2,j), Vg(i-1,j), v0, Vg(i+1,j), Vg(i+2,j), ubar) + upwind3(Vg(i,j-2), Vg(i,j-1), v0, Vg(i,j+1), Vg(i,j+2), v0)) / h;
  let Fb = cellAt(vec2i(i, j-1)); let Ft = cellAt(vec2i(i, j));
  let rho = 0.5 * (density(Fb) + density(Ft));
  let tyt = 2.0 * muCell(i, j) * (Vg(i, j+1) - v0) / h; let tyb = 2.0 * muCell(i, j-1) * (v0 - Vg(i, j-1)) / h;
  let visc = ((tyt - tyb) + (tauxy(i+1, j) - tauxy(i, j))) / (h * rho);
  let kf = faceCurvature(K[i + (j-1) * nx], K[i + j * nx]);
  let tension = params.sigma * kf * (Ft - Fb) / (h * rho);
  let r = vec2f((f32(i) + 0.5) * h, f32(j) * h) - grid.pivot;
  let body = (1.0 - params.rho0 / rho) * S.gEff.y - S.alpha * r.x + S.omega * S.omega * r.y - 2.0 * S.omega * ubar;
  let gradP = (P[i + j * nx] - P[i + (j-1) * nx]) / (h * rho);
  let rhs = -params.advect * adv + visc + tension + body;
  Vout[o] = S.wOld * Vbase[o] + S.wNew * (v0 + dt * rhs) - S.dtProj * gradP;`;
KERNELS.momentumU = { bindings: [...MOMENTUM_BINDINGS, ['Ubase', 'read'], ['Uout', 'write']], src: MOMENTUM_COMMON + onGrid(MOMENTUM_U) };
KERNELS.momentumV = { bindings: [...MOMENTUM_BINDINGS, ['Vbase', 'read'], ['Vout', 'write']], src: MOMENTUM_COMMON + onGrid(MOMENTUM_V) };
// both components in one dispatch over (nx + 1) × (ny + 1); needs 9 storage buffers, so only
// where the device allows more than WebGPU's guaranteed 8
KERNELS.momentum = {
  bindings: [...MOMENTUM_BINDINGS, ['Ubase', 'read'], ['Uout', 'write'], ['Vbase', 'read'], ['Vout', 'write']],
  src: MOMENTUM_COMMON + fusedOnGrid([MOMENTUM_U, MOMENTUM_V]),
};

// ---------- pressure projection and multigrid ----------
const DENSITY = `fn density(F0: f32) -> f32 { let F = clamp(F0, 0.0, 1.0); return F * params.rho1 + (1.0 - F) * params.rho2; }`;
KERNELS.beta = {       // β on the x and y faces, one dispatch over (nx + 1) × (ny + 1)
  bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['BetaX', 'write'], ['BetaY', 'write']],
  src: CELL_AT + DENSITY + fusedOnGrid([`
  if (c.x > nx || c.y >= ny) { return; }
  let o = c.x + c.y * (nx + 1);
  if (c.x == 0 || c.x == nx) { BetaX[o] = 0.0; return; }
  BetaX[o] = 2.0 / (density(cellAt(c - vec2i(1, 0))) + density(cellAt(c)));`, `
  if (c.x >= nx || c.y > ny) { return; }
  let o = c.x + c.y * nx;
  if (c.y == 0 || c.y == ny) { BetaY[o] = 0.0; return; }
  BetaY[o] = 2.0 / (density(cellAt(c - vec2i(0, 1))) + density(cellAt(c)));`]),
};
// dispatched over (w + 1) × (h + 1) with the coarse level's uniforms; the fine level is twice as large
KERNELS.coarsenBeta = {
  bindings: [['lvl', 'level'], ['FineX', 'read'], ['FineY', 'read'], ['BetaX', 'write'], ['BetaY', 'write']],
  src: fusedOnLevel([`
  if (c.x > w || c.y >= hh) { return; }
  let wf = 2 * w;
  BetaX[c.x + c.y * (w + 1)] = 0.5 * (FineX[2 * c.x + 2 * c.y * (wf + 1)] + FineX[2 * c.x + (2 * c.y + 1) * (wf + 1)]);`, `
  if (c.x >= w || c.y > hh) { return; }
  let wf = 2 * w;
  BetaY[c.x + c.y * w] = 0.5 * (FineY[2 * c.x + 2 * c.y * wf] + FineY[2 * c.x + 1 + 2 * c.y * wf]);`]),
};
KERNELS.divergence = {
  bindings: [['grid', 'grid'], ['U', 'read'], ['V', 'read'], ['Rhs', 'write']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx; let ou = c.x + c.y * (nx + 1);
  Rhs[o] = (U[ou + 1] - U[ou] + V[o + nx] - V[o]) / h;`),
};
// returns (weighted sum of the neighbours, sum of the weights)
const STENCIL = `
fn phiAt(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(lvl.nx - 1, lvl.ny - 1)); return Phi[q.x + q.y * lvl.nx]; }
fn stencil(c: vec2i) -> vec2f {
  let w = lvl.nx;
  let bw = Bx[c.x + c.y * (w + 1)]; let be = Bx[c.x + 1 + c.y * (w + 1)];
  let bs = By[c.x + c.y * w]; let bn = By[c.x + (c.y + 1) * w];
  let s = bw * phiAt(c - vec2i(1, 0)) + be * phiAt(c + vec2i(1, 0)) + bs * phiAt(c - vec2i(0, 1)) + bn * phiAt(c + vec2i(0, 1));
  return vec2f(s, bw + be + bs + bn);
}`;
// in-place half sweep of red-black Gauss–Seidel; with zeroGuess the other colour is set to 0
KERNELS.smooth = {
  bindings: [['lvl', 'level'], ['variant', 'variant'], ['Phi', 'write'], ['Rhs', 'read'], ['Bx', 'read'], ['By', 'read']],
  src: STENCIL + onLevel(`
  if (c.x >= w || c.y >= hh) { return; }
  let o = c.x + c.y * w;
  if (((c.x + c.y) & 1) != variant.color) { if (variant.zeroGuess == 1) { Phi[o] = 0.0; } return; }
  let sd = stencil(c);
  let s = select(sd.x, 0.0, variant.zeroGuess == 1);
  Phi[o] = (s - hl * hl * Rhs[o]) / sd.y;`),
};
// residual of the fine level averaged onto the coarse one: dispatched over coarse cells with the fine level's uniforms
KERNELS.restrictResidual = {
  bindings: [['lvl', 'level'], ['Phi', 'read'], ['Rhs', 'read'], ['Bx', 'read'], ['By', 'read'], ['RhsCoarse', 'write']],
  src: STENCIL + `
fn residual(c: vec2i) -> f32 { let sd = stencil(c); return Rhs[c.x + c.y * lvl.nx] - (sd.x - sd.y * Phi[c.x + c.y * lvl.nx]) / (lvl.h * lvl.h); }
` + onLevel(`
  let wc = lvl.coarseNx; let hc = lvl.coarseNy;
  if (c.x >= wc || c.y >= hc) { return; }
  let f = c * 2;
  RhsCoarse[c.x + c.y * wc] = 0.25 * (residual(f) + residual(f + vec2i(1, 0)) + residual(f + vec2i(0, 1)) + residual(f + vec2i(1, 1)));`),
};
KERNELS.prolong = {
  bindings: [['lvl', 'level'], ['Phi', 'write'], ['Coarse', 'read']],
  src: `
fn E(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(lvl.coarseNx - 1, lvl.coarseNy - 1)); return Coarse[q.x + q.y * lvl.coarseNx]; }
` + onLevel(`
  if (c.x >= w || c.y >= hh) { return; }
  let I = c / 2; let s = vec2i(select(1, -1, (c.x & 1) == 0), select(1, -1, (c.y & 1) == 0));
  let e = 0.5625 * E(I) + 0.1875 * (E(I + vec2i(s.x, 0)) + E(I + vec2i(0, s.y))) + 0.0625 * E(I + s);
  Phi[c.x + c.y * w] += e;`),
};
// The whole coarsest level in one workgroup: red-black SOR on φ held in shared memory, enough
// iterations to cut the error about a hundredfold, then the mean removed (pure Neumann problem).
// Dispatched as a single workgroup.
KERNELS.smallSolve = {
  bindings: [['lvl', 'level'], ['Phi', 'write'], ['Rhs', 'read'], ['Bx', 'read'], ['By', 'read']],
  src: `
const T = 256;
var<workgroup> x: array<f32, ${SMALL_SOLVE_CELLS}>;
var<workgroup> part: array<f32, T>;
@compute @workgroup_size(T)
fn main(@builtin(local_invocation_index) li: u32) {
  let t = i32(li);
  let w = lvl.nx; let hh = lvl.ny; let n = w * hh; let h2 = lvl.h * lvl.h; let omega = lvl.sorOmega;
  for (var k = t; k < n; k += T) { x[k] = 0.0; }
  workgroupBarrier();
  let iters = i32(0.6 * f32(max(w, hh))) + 10;
  for (var it = 0; it < iters; it++) {
    for (var color = 0; color < 2; color++) {
      for (var k = t; k < n; k += T) {
        let i = k % w; let j = k / w;
        if (((i + j) & 1) == color) {
          let bw = Bx[i + j * (w + 1)]; let be = Bx[i + 1 + j * (w + 1)];
          let bs = By[i + j * w]; let bn = By[i + (j + 1) * w];
          var s = 0.0;
          if (i > 0) { s += bw * x[k - 1]; }
          if (i < w - 1) { s += be * x[k + 1]; }
          if (j > 0) { s += bs * x[k - w]; }
          if (j < hh - 1) { s += bn * x[k + w]; }
          x[k] += omega * ((s - h2 * Rhs[k]) / (bw + be + bs + bn) - x[k]);
        }
      }
      workgroupBarrier();
    }
  }
  var m = 0.0;
  for (var k = t; k < n; k += T) { m += x[k]; }
  part[t] = m;
  workgroupBarrier();
  for (var s = T / 2; s > 0; s /= 2) {
    if (t < s) { part[t] += part[t + s]; }
    workgroupBarrier();
  }
  let mean = part[0] / f32(n);
  for (var k = t; k < n; k += T) { Phi[k] = x[k] - mean; }
}`,
};
// u and v made divergence-free, and the pressure updated: one dispatch over (nx + 1) × (ny + 1)
KERNELS.correct = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['variant', 'variant'], ['U', 'read'], ['V', 'read'], ['Phi', 'read'],
    ['Bx', 'read'], ['By', 'read'], ['Uout', 'write'], ['Vout', 'write'], ['P', 'write']],
  src: fusedOnGrid([`
  if (c.x > nx || c.y >= ny) { return; }
  let o = c.x + c.y * (nx + 1);
  if (c.x == 0 || c.x == nx) { Uout[o] = 0.0; return; }
  Uout[o] = U[o] - Bx[o] * (Phi[c.x + c.y * nx] - Phi[c.x - 1 + c.y * nx]) / h;`, `
  if (c.x >= nx || c.y > ny) { return; }
  let o = c.x + c.y * nx;
  if (c.y == 0 || c.y == ny) { Vout[o] = 0.0; return; }
  Vout[o] = V[o] - By[o] * (Phi[o] - Phi[o - nx]) / h;`, `
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx;
  P[o] += Phi[o] / params.stage[variant.stage].dtProj;`]),
};
KERNELS.copy = {
  bindings: [['grid', 'grid'], ['Src', 'read'], ['Dst', 'write']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  Dst[c.x + c.y * nx] = Src[c.x + c.y * nx];`),
};

// ---------- diagnostics ----------
KERNELS.stats = {
  bindings: [['grid', 'grid'], ['params', 'params'], ['Fs', 'read'], ['U', 'read'], ['V', 'read'], ['Out', 'write4']],
  src: onGrid(`
  if (c.x >= nx || c.y >= ny) { return; }
  let o = c.x + c.y * nx; let ou = c.x + c.y * (nx + 1);
  let F = Fs[o];
  let u = 0.5 * (U[ou] + U[ou + 1]); let v = 0.5 * (V[o] + V[o + nx]);
  let um = max(max(abs(U[ou]), abs(U[ou + 1])), max(abs(V[o]), abs(V[o + nx])));
  let Fq = clamp(F, 0.0, 1.0); let rho = Fq * params.rho1 + (1.0 - Fq) * params.rho2;
  Out[o] = vec4f(F, 0.5 * rho * (u * u + v * v) * h * h, um, max(-F, F - 1.0));`),
};
KERNELS.reduce = {
  bindings: [['red', 'reduce'], ['In', 'read4'], ['Out', 'write4']],
  src: `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec2i(gid.xy);
  if (c.x >= red.nx || c.y >= red.ny) { return; }
  var a = vec4f(0.0, 0.0, 0.0, -1e30);
  for (var y = 0; y < 4; y++) { for (var x = 0; x < 4; x++) {
    let q = c * 4 + vec2i(x, y);
    if (q.x < red.inNx && q.y < red.inNy) { let t = In[q.x + q.y * red.inNx]; a = vec4f(a.xy + t.xy, max(a.z, t.z), max(a.w, t.w)); }
  } }
  Out[c.x + c.y * red.nx] = a;
}`,
};

// ---------- drawing (same picture as the WebGL render shader) ----------
export const RENDER_WGSL = `
struct View {
  res: vec2f, origin: vec2f,          // canvas size (px); lab position of pixel (0,0)
  scale: f32, X: f32, th: f32, wall: f32,   // metres per pixel; sway; roll angle; wall thickness
  L: f32, Hs: f32, pivot: vec2f,
  nx: i32, ny: i32, mode: i32, _pad: i32,
};
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> Fb: array<f32>;
@group(0) @binding(2) var<storage, read> Ub: array<f32>;
@group(0) @binding(3) var<storage, read> Vb: array<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(p * 2.0 - 1.0, 0.0, 1.0); }
fn Fat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx - 1, view.ny - 1)); return Fb[q.x + q.y * view.nx]; }
fn Uat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx, view.ny - 1)); return Ub[q.x + q.y * (view.nx + 1)]; }
fn Vat(c: vec2i) -> f32 { let q = clamp(c, vec2i(0), vec2i(view.nx - 1, view.ny)); return Vb[q.x + q.y * view.nx]; }
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fc = vec2f(pos.x, view.res.y - pos.y);                 // y up, like gl_FragCoord
  let w = view.origin + fc * view.scale;
  let d = w - vec2f(view.X, 0.0);
  let cs = cos(view.th); let sn = sin(view.th);
  let b = vec2f(cs * d.x + sn * d.y, -sn * d.x + cs * d.y) + view.pivot;
  let h = view.L / f32(view.nx);
  let q = b / h - 0.5; let i = vec2i(floor(q)); let fr = q - vec2f(i);
  let f = mix(mix(Fat(i), Fat(i + vec2i(1, 0)), fr.x), mix(Fat(i + vec2i(0, 1)), Fat(i + vec2i(1, 1)), fr.x), fr.y);
  let fw = max(fwidth(f), 1e-4);
  let L = view.L; let Hs = view.Hs;
  let outside = max(max(-b.x, b.x - L), max(-b.y, b.y - Hs));
  let bg = mix(vec3f(0.018, 0.035, 0.06), vec3f(0.03, 0.06, 0.09), fc.y / view.res.y);
  if (outside > 0.0) {
    var col = bg;
    if (outside < view.wall) { col = vec3f(0.55, 0.66, 0.74) * (0.8 + 0.2 * smoothstep(0.0, view.wall, outside)); }
    return vec4f(col, 1.0);
  }
  let a = clamp((f - 0.5) / fw + 0.5, 0.0, 1.0);
  let yb = b.y / Hs;
  let oil = mix(vec3f(0.79, 0.79, 0.81), vec3f(0.88, 0.88, 0.90), yb);
  let water = mix(vec3f(0.03, 0.22, 0.66), vec3f(0.06, 0.38, 0.88), clamp(yb * 1.6, 0.0, 1.0));
  var col = mix(oil, water, a);
  let edge = 1.0 - smoothstep(0.5, 1.6, abs(f - 0.5) / fw);
  let rim = 1.0 - smoothstep(0.5, 3.5, abs(f - 0.5) / fw);
  col = mix(col, vec3f(0.25, 0.76, 0.90), 0.55 * rim * a);
  col = mix(col, vec3f(0.10, 0.16, 0.22), 0.6 * edge);
  if (view.mode > 0) {
    let k = vec2i(floor(b / h + 0.5));
    let vort = ((Vat(k) - Vat(k - vec2i(1, 0))) - (Uat(k) - Uat(k - vec2i(0, 1)))) / h;
    let ic = vec2i(floor(b / h));
    let uc = 0.5 * (Uat(ic) + Uat(ic + vec2i(1, 0))); let vc = 0.5 * (Vat(ic) + Vat(ic + vec2i(0, 1)));
    let gcol = vec3f(0.10, 0.12, 0.14);
    var m: vec3f;
    if (view.mode == 1) {
      let t = clamp(vort / 30.0, -1.0, 1.0);
      m = select(mix(gcol, vec3f(0.2, 0.75, 1.0), sqrt(-t)), mix(gcol, vec3f(1.0, 0.35, 0.2), sqrt(max(t, 0.0))), t > 0.0);
    } else {
      let t = clamp(length(vec2f(uc, vc)) / 0.25, 0.0, 1.0);
      m = mix(vec3f(0.05, 0.05, 0.12), vec3f(0.95, 0.9, 0.4), sqrt(t));
    }
    col = mix(m, col, 0.18);
    col = mix(col, vec3f(0.0), 0.6 * edge);
  }
  return vec4f(pow(col, vec3f(0.95)), 1.0);
}`;
