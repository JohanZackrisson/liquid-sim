// GLSL fragment shaders of the WebGL2 solver. Each one computes one output texture
// (one value per pixel = per grid cell or face). See solver.ts for the order they run in.

import { DIRECT_SOLVE_CELLS } from '../physics';
import { ACRYLIC_SHADERS } from './acrylic';

type Axis = 'x' | 'y';

// ======================================================================================
// GLSL kernels
// ======================================================================================

// Common header. N = size of the output grid, h = cell size.
const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform ivec2 N;
uniform float h;
out vec4 o;
// value of a cell-centred texture, with cells outside the grid clamped to the nearest edge
float cellAt(sampler2D t, ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(t,c,0).r; }
`;

// PLIC geometry in a unit cell. The interface is the line m1·x + m2·y = a with m1, m2 >= 0, m1 + m2 = 1.
const PLIC = `
// area below the line, given the line constant a
float cutVolume(float m1, float m2, float a){
  if (a <= 0.0) return 0.0;
  if (a >= 1.0) return 1.0;
  float mn = min(m1,m2), mx = max(m1,m2);
  if (a < mn) return a*a/(2.0*mn*mx);
  if (a <= mx) return (a - 0.5*mn)/mx;
  float b = 1.0 - a; return 1.0 - b*b/(2.0*mn*mx);
}
// inverse: the line constant a that cuts off volume V
float lineConstant(float m1, float m2, float V){
  V = clamp(V,0.0,1.0);
  float mn = min(m1,m2), mx = max(m1,m2);
  float V1 = 0.5*mn/mx;
  if (V < V1) return sqrt(2.0*mn*mx*V);
  if (V <= 1.0 - V1) return V*mx + 0.5*mn;
  return 1.0 - sqrt(2.0*mn*mx*(1.0-V));
}
// Mixed Youngs-centred interface normal m = -grad F (points from water into oil), scaled so |mx|+|my| = 1.
// Picks whichever of the Youngs and the centred-column estimates is closer to a grid axis.
vec2 interfaceNormal(sampler2D t, ivec2 c){
  float f[9];
  for (int dy=-1; dy<=1; dy++) for (int dx=-1; dx<=1; dx++) f[(dx+1)+3*(dy+1)] = cellAt(t, c+ivec2(dx,dy));
  #define FF(a,b) f[(a+1)+3*(b+1)]
  // Youngs: Sobel-type gradient
  float gx = (FF(1,1)+2.0*FF(1,0)+FF(1,-1)) - (FF(-1,1)+2.0*FF(-1,0)+FF(-1,-1));
  float gy = (FF(1,1)+2.0*FF(0,1)+FF(-1,1)) - (FF(1,-1)+2.0*FF(0,-1)+FF(-1,-1));
  vec2 mY = -vec2(gx,gy);
  float sY = abs(mY.x)+abs(mY.y);
  if (sY < 1e-9) return vec2(0.0);
  mY /= sY;
  // centred: column heights (interface as y(x)) and row widths (interface as x(y))
  float hl = FF(-1,-1)+FF(-1,0)+FF(-1,1), hr = FF(1,-1)+FF(1,0)+FF(1,1);
  vec2 mCy = vec2(-(hr-hl)*0.5, mY.y >= 0.0 ? 1.0 : -1.0);
  mCy /= abs(mCy.x)+abs(mCy.y);
  float wb = FF(-1,-1)+FF(0,-1)+FF(1,-1), wt = FF(-1,1)+FF(0,1)+FF(1,1);
  vec2 mCx = vec2(mY.x >= 0.0 ? 1.0 : -1.0, -(wt-wb)*0.5);
  mCx /= abs(mCx.x)+abs(mCx.y);
  vec2 mC = abs(mCy.y) >= abs(mCx.x) ? mCy : mCx;
  float dY = max(abs(mY.x),abs(mY.y)), dC = max(abs(mC.x),abs(mC.y));
  return dY > dC ? mY : mC;
  #undef FF
}
`;

// Water volume (in cell units) carried through each face during one directional sweep:
// the part of the upwind cell's PLIC polygon that lies within distance |u|·dt of the face.
// Written for the x direction; the y version swaps the roles of the axes.
const fluxKernel = (axis: Axis) => {
  const X = axis === 'x';
  const e = X ? 'ivec2(1,0)' : 'ivec2(0,1)';
  const along = X ? 'x' : 'y', across = X ? 'y' : 'x';
  return HEADER + PLIC + `
uniform sampler2D tF, tVel; uniform float dt;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.${along}==0 || c.${along}==N.${along}) { o = vec4(0); return; }   // walls
  float u = texelFetch(tVel,c,0).r;
  float courant = abs(u)*dt/h;
  ivec2 up = u > 0.0 ? c - ${e} : c;                         // upwind cell
  float Fup = texelFetch(tF,up,0).r;
  float frac = Fup;                                           // full or empty cell: no geometry needed
  if (Fup > 1e-6 && Fup < 1.0-1e-6 && courant > 0.0) {
    vec2 m = interfaceNormal(tF,up);
    if (m != vec2(0.0)) {
      float a = lineConstant(abs(m.x),abs(m.y),Fup);
      float s0 = u > 0.0 ? 1.0 - courant : 0.0;              // start of the outgoing strip
      if (m.${along} < 0.0) s0 = 1.0 - s0 - courant;
      float m1 = abs(m.${along})*courant, m2 = abs(m.${across}), s = m1+m2;
      frac = cutVolume(m1/s, m2/s, (a - abs(m.${along})*s0)/s);
    }
  }
  o = vec4(sign(u)*courant*frac, 0, 0, 0);
}`;
};

// Apply one directional sweep. The dilation term (cc · du/dx · dt, with cc fixed from the start of
// the step) makes the split scheme exactly conservative (Weymouth & Yue 2010).
const updateKernel = (axis: Axis) => {
  const e = axis === 'x' ? 'ivec2(1,0)' : 'ivec2(0,1)';
  return HEADER + `
uniform sampler2D tF, tFstart, tFlux, tVel; uniform float dt;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float F = texelFetch(tF,c,0).r;
  float cc = texelFetch(tFstart,c,0).r > 0.5 ? 1.0 : 0.0;
  float du = texelFetch(tVel,c+${e},0).r - texelFetch(tVel,c,0).r;
  F += -(texelFetch(tFlux,c+${e},0).r - texelFetch(tFlux,c,0).r) + cc*du*dt/h;
  o = vec4(F,0,0,0);
}`;
};

export const SHADERS: Record<string, string> = {
  fluxX: fluxKernel('x'),
  fluxY: fluxKernel('y'),
  updateX: updateKernel('x'),
  updateY: updateKernel('y'),

  // Curvature from height functions: sum F over a 7-cell column (or row) for three neighbouring
  // columns and differentiate. Where the column does not span the interface cleanly, fall back to
  // the divergence of normals at the cell corners (flagged by K.z = 0 and replaced in curvatureFill).
  curvature: HEADER + `
uniform sampler2D tF;
float Fc(ivec2 c){ return clamp(cellAt(tF,c),0.0,1.0); }
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float fmin = 1.0, fmax = 0.0;
  for (int dy=-1; dy<=1; dy++) for (int dx=-1; dx<=1; dx++){ float f = Fc(c+ivec2(dx,dy)); fmin=min(fmin,f); fmax=max(fmax,f); }
  if (fmax - fmin < 1e-4) { o = vec4(0); return; }            // no interface nearby
  float gx = (Fc(c+ivec2(1,1))+2.0*Fc(c+ivec2(1,0))+Fc(c+ivec2(1,-1))) - (Fc(c+ivec2(-1,1))+2.0*Fc(c+ivec2(-1,0))+Fc(c+ivec2(-1,-1)));
  float gy = (Fc(c+ivec2(1,1))+2.0*Fc(c+ivec2(0,1))+Fc(c+ivec2(-1,1))) - (Fc(c+ivec2(1,-1))+2.0*Fc(c+ivec2(0,-1))+Fc(c+ivec2(-1,-1)));
  bool vertical = abs(gy) >= abs(gx);                         // interface closer to horizontal: use columns
  ivec2 ea = vertical ? ivec2(0,1) : ivec2(1,0);              // along a column
  ivec2 eb = vertical ? ivec2(1,0) : ivec2(0,1);              // across columns
  float g = vertical ? gy : gx;
  float lowEnd = g < 0.0 ? 1.0 : 0.0;                         // F expected at the low end of the column
  float hs[3]; bool ok = true;
  for (int k=-1; k<=1; k++){
    float s = 0.0;
    for (int l=-3; l<=3; l++) s += Fc(c + k*eb + l*ea);
    hs[k+1] = s;
    float fa = Fc(c + k*eb - 3*ea), fb = Fc(c + k*eb + 3*ea);
    if (abs(fa-lowEnd) > 0.02 || abs(fb-(1.0-lowEnd)) > 0.02) ok = false;   // column must be full at one end, empty at the other
  }
  float kappa;
  if (ok) {
    float hp = 0.5*(hs[2]-hs[0]), hpp = hs[2]-2.0*hs[1]+hs[0];
    kappa = -hpp/(h*pow(1.0+hp*hp,1.5));
  } else {
    vec2 nn[4]; int q = 0;                                     // corner normals: 0=SW, 1=SE, 2=NW, 3=NE
    for (int cy=0; cy<=1; cy++) for (int cx=0; cx<=1; cx++){
      ivec2 b = c + ivec2(cx-1, cy-1);
      float f00=Fc(b), f10=Fc(b+ivec2(1,0)), f01=Fc(b+ivec2(0,1)), f11=Fc(b+ivec2(1,1));
      vec2 gg = vec2((f10+f11)-(f00+f01), (f01+f11)-(f00+f10));
      nn[q++] = gg/max(length(gg),1e-8);
    }
    kappa = -(0.5*(nn[3].x+nn[1].x-nn[2].x-nn[0].x) + 0.5*(nn[3].y+nn[2].y-nn[1].y-nn[0].y))/h;
    kappa = clamp(kappa, -1.0/h, 1.0/h);
  }
  o = vec4(kappa, ok ? 1.0 : 0.02, ok ? 1.0 : 0.0, 0);
}`,

  // Replace fallback curvatures by a distance-weighted mean of height-function values within 2 cells.
  curvatureFill: HEADER + `
uniform sampler2D tK;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 k = texelFetch(tK,c,0);
  if (k.y == 0.0 || k.z > 0.0) { o = k; return; }
  float s = 0.0, w = 0.0;
  for (int dy=-2; dy<=2; dy++) for (int dx=-2; dx<=2; dx++){
    ivec2 q = clamp(c+ivec2(dx,dy), ivec2(0), N-1);
    vec4 kk = texelFetch(tK,q,0);
    if (kk.z > 0.0) { float ww = 1.0/float(1+dx*dx+dy*dy); s += ww*kk.x; w += ww; }
  }
  o = w > 0.0 ? vec4(s/w, 0.5, 0.0, 0.0) : k;
}`,
};

// ---------- momentum ----------
// One RK stage for a face velocity:  out = wOld·base + wNew·(u + dt·RHS(u)) - dtProj·∇P/ρ
// where RHS = -advection + viscous stress + surface tension + body forces.
// Stage 1: wOld = 0, wNew = 1.  Stage 2: wOld = wNew = 1/2.
const MOMENTUM_COMMON = HEADER + `
uniform sampler2D tU, tV, tUbase, tVbase, tF, tK, tP;
uniform float wOld, wNew, dt, dtProj, advect;
uniform float rho1, rho2, mu1, mu2, sigma, rho0;
uniform vec2 gEff;            // gravity minus sway acceleration, in the tank frame
uniform float omega, alpha;   // roll rate and roll acceleration
uniform vec2 pivot;
float density(float F){ F = clamp(F,0.0,1.0); return F*rho1 + (1.0-F)*rho2; }
float viscosity(float F){ F = clamp(F,0.0,1.0); return F*mu1 + (1.0-F)*mu2; }
float Fcell(int i,int j){ return cellAt(tF, ivec2(i,j)); }
float muCell(int i,int j){ return viscosity(Fcell(i,j)); }
// harmonic mean of the four cells around corner (i,j)
float muCorner(int i,int j){ return 4.0/(1.0/muCell(i-1,j-1)+1.0/muCell(i,j-1)+1.0/muCell(i-1,j)+1.0/muCell(i,j)); }
// velocities with ghost values mirrored across no-slip walls
float Ug(int i,int j){ float s=1.0;
  if(i<0){i=-i;s=-s;} else if(i>N.x){i=2*N.x-i;s=-s;}
  if(j<0){j=-1-j;s=-s;} else if(j>N.y-1){j=2*N.y-1-j;s=-s;}
  i=clamp(i,0,N.x); j=clamp(j,0,N.y-1);
  return s*texelFetch(tU,ivec2(i,j),0).r; }
float Vg(int i,int j){ float s=1.0;
  if(j<0){j=-j;s=-s;} else if(j>N.y){j=2*N.y-j;s=-s;}
  if(i<0){i=-1-i;s=-s;} else if(i>N.x-1){i=2*N.x-1-i;s=-s;}
  i=clamp(i,0,N.x-1); j=clamp(j,0,N.y);
  return s*texelFetch(tV,ivec2(i,j),0).r; }
// shear stress at corner (i,j)
float tauxy(int i,int j){ return muCorner(i,j)*((Ug(i,j)-Ug(i,j-1)) + (Vg(i,j)-Vg(i-1,j)))/h; }
// a·du/dx with the 3rd-order upwind-biased stencil (times h)
float upwind3(float um2, float um1, float u0, float up1, float up2, float a){
  return a > 0.0 ? a*(2.0*up1 + 3.0*u0 - 6.0*um1 + um2)/6.0 : a*(-up2 + 6.0*up1 - 3.0*u0 - 2.0*um1)/6.0;
}
// curvature at a face: weighted mean of the two neighbouring cells
float faceCurvature(vec4 ka, vec4 kb){ float w = ka.y + kb.y; return w > 0.0 ? (ka.x*ka.y + kb.x*kb.y)/w : 0.0; }
`;

SHADERS.momentumU = MOMENTUM_COMMON + `
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy); int i=c.x, j=c.y;
  if (i==0 || i==N.x) { o = vec4(0); return; }
  float u0 = Ug(i,j);
  float vbar = 0.25*(Vg(i-1,j)+Vg(i,j)+Vg(i-1,j+1)+Vg(i,j+1));
  float adv = (upwind3(Ug(i-2,j),Ug(i-1,j),u0,Ug(i+1,j),Ug(i+2,j),u0) + upwind3(Ug(i,j-2),Ug(i,j-1),u0,Ug(i,j+1),Ug(i,j+2),vbar))/h;
  float Fl = Fcell(i-1,j), Fr = Fcell(i,j);
  float rho = 0.5*(density(Fl)+density(Fr));
  float txr = 2.0*muCell(i,j)*(Ug(i+1,j)-u0)/h, txl = 2.0*muCell(i-1,j)*(u0-Ug(i-1,j))/h;
  float visc = ((txr-txl) + (tauxy(i,j+1)-tauxy(i,j)))/(h*rho);
  float kf = faceCurvature(texelFetch(tK,ivec2(i-1,j),0), texelFetch(tK,ivec2(i,j),0));
  float tension = sigma*kf*(Fr-Fl)/(h*rho);
  vec2 r = vec2(float(i)*h, (float(j)+0.5)*h) - pivot;
  // reduced gravity + Euler + centrifugal + Coriolis
  float body = (1.0 - rho0/rho)*gEff.x + alpha*r.y + omega*omega*r.x + 2.0*omega*vbar;
  float gradP = (texelFetch(tP,ivec2(i,j),0).r - texelFetch(tP,ivec2(i-1,j),0).r)/(h*rho);
  float rhs = -advect*adv + visc + tension + body;
  o = vec4(wOld*texelFetch(tUbase,c,0).r + wNew*(u0 + dt*rhs) - dtProj*gradP, 0,0,0);
}`;

SHADERS.momentumV = MOMENTUM_COMMON + `
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy); int i=c.x, j=c.y;
  if (j==0 || j==N.y) { o = vec4(0); return; }
  float v0 = Vg(i,j);
  float ubar = 0.25*(Ug(i,j-1)+Ug(i+1,j-1)+Ug(i,j)+Ug(i+1,j));
  float adv = (upwind3(Vg(i-2,j),Vg(i-1,j),v0,Vg(i+1,j),Vg(i+2,j),ubar) + upwind3(Vg(i,j-2),Vg(i,j-1),v0,Vg(i,j+1),Vg(i,j+2),v0))/h;
  float Fb = Fcell(i,j-1), Ft = Fcell(i,j);
  float rho = 0.5*(density(Fb)+density(Ft));
  float tyt = 2.0*muCell(i,j)*(Vg(i,j+1)-v0)/h, tyb = 2.0*muCell(i,j-1)*(v0-Vg(i,j-1))/h;
  float visc = ((tyt-tyb) + (tauxy(i+1,j)-tauxy(i,j)))/(h*rho);
  float kf = faceCurvature(texelFetch(tK,ivec2(i,j-1),0), texelFetch(tK,ivec2(i,j),0));
  float tension = sigma*kf*(Ft-Fb)/(h*rho);
  vec2 r = vec2((float(i)+0.5)*h, float(j)*h) - pivot;
  float body = (1.0 - rho0/rho)*gEff.y - alpha*r.x + omega*omega*r.y - 2.0*omega*ubar;
  float gradP = (texelFetch(tP,ivec2(i,j),0).r - texelFetch(tP,ivec2(i,j-1),0).r)/(h*rho);
  float rhs = -advect*adv + visc + tension + body;
  o = vec4(wOld*texelFetch(tVbase,c,0).r + wNew*(v0 + dt*rhs) - dtProj*gradP, 0,0,0);
}`;

// ---------- pressure projection and multigrid ----------
// Solve  div( (1/ρ) grad φ ) = div u*  with the face coefficients β = 1/ρ, then u = u* - β grad φ.

// β on the faces of the finest level (zero on the walls, which gives the Neumann boundary condition)
const betaKernel = (axis: Axis) => {
  const e = axis === 'x' ? 'ivec2(1,0)' : 'ivec2(0,1)', along = axis;
  return HEADER + `
uniform sampler2D tF; uniform float rho1, rho2;
float density(float F){ F = clamp(F,0.0,1.0); return F*rho1 + (1.0-F)*rho2; }
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.${along}==0 || c.${along}==N.${along}) { o = vec4(0); return; }
  o = vec4(2.0/(density(cellAt(tF,c-${e}))+density(cellAt(tF,c))),0,0,0); }`;
};
SHADERS.betaX = betaKernel('x');
SHADERS.betaY = betaKernel('y');

// β on a coarse level: mean of the two fine faces that make up each coarse face
SHADERS.coarsenBetaX = HEADER + `
uniform sampler2D tBeta; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  o = vec4(0.5*(texelFetch(tBeta,ivec2(2*c.x,2*c.y),0).r + texelFetch(tBeta,ivec2(2*c.x,2*c.y+1),0).r),0,0,0); }`;
SHADERS.coarsenBetaY = HEADER + `
uniform sampler2D tBeta; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  o = vec4(0.5*(texelFetch(tBeta,ivec2(2*c.x,2*c.y),0).r + texelFetch(tBeta,ivec2(2*c.x+1,2*c.y),0).r),0,0,0); }`;

SHADERS.divergence = HEADER + `
uniform sampler2D tU, tV; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float d = texelFetch(tU,c+ivec2(1,0),0).r - texelFetch(tU,c,0).r + texelFetch(tV,c+ivec2(0,1),0).r - texelFetch(tV,c,0).r;
  o = vec4(d/h,0,0,0); }`;

// The 5-point variable-coefficient Laplacian, split as  L φ = (s - d·φ_c)/h²
// with s the weighted sum of the neighbours and d the sum of the weights.
// PN is the size of the grid φ lives on (N by default).
const LAPLACIAN = `
uniform sampler2D tPhi, tRhs, tBx, tBy;
#ifndef PN
#define PN N
#endif
float phiAt(ivec2 c){ c = clamp(c, ivec2(0), PN-1); return texelFetch(tPhi,c,0).r; }
void stencil(ivec2 c, out float s, out float d){
  float bw = texelFetch(tBx,c,0).r, be = texelFetch(tBx,c+ivec2(1,0),0).r;
  float bs = texelFetch(tBy,c,0).r, bn = texelFetch(tBy,c+ivec2(0,1),0).r;
  s = bw*phiAt(c-ivec2(1,0)) + be*phiAt(c+ivec2(1,0)) + bs*phiAt(c-ivec2(0,1)) + bn*phiAt(c+ivec2(0,1));
  d = bw+be+bs+bn;
}`;

// Half a red-black Gauss–Seidel sweep: update the cells of one colour, copy the others.
// With zeroGuess = 1 the current approximation is taken to be zero (saves clearing the texture).
SHADERS.smooth = HEADER + LAPLACIAN + `
uniform int color, zeroGuess;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float p = zeroGuess == 1 ? 0.0 : texelFetch(tPhi,c,0).r;
  if (((c.x+c.y)&1) != color) { o = vec4(p,0,0,0); return; }
  float s, d; stencil(c,s,d);
  if (zeroGuess == 1) s = 0.0;
  o = vec4((s - h*h*texelFetch(tRhs,c,0).r)/d,0,0,0); }`;

// Residual on the fine level, averaged straight onto the coarse level (output grid = coarse).
SHADERS.restrictResidual = HEADER + `
uniform ivec2 Nfine;
#define PN Nfine
` + LAPLACIAN + `
uniform float hFine;
float residual(ivec2 c){ float s, d; stencil(c,s,d); return texelFetch(tRhs,c,0).r - (s - d*texelFetch(tPhi,c,0).r)/(hFine*hFine); }
void main(){ ivec2 c = ivec2(gl_FragCoord.xy)*2;
  o = vec4(0.25*(residual(c)+residual(c+ivec2(1,0))+residual(c+ivec2(0,1))+residual(c+ivec2(1,1))),0,0,0); }`;

// Coarsest level (at most 64 cells): every fragment runs 60 SOR sweeps over the whole level
// in registers and keeps its own value. The mean is removed (the pressure is defined up to a constant).
SHADERS.coarseSolve = HEADER + `
uniform sampler2D tRhs, tBx, tBy; uniform float sorOmega;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float x[${DIRECT_SOLVE_CELLS}], r[${DIRECT_SOLVE_CELLS}], bw[${DIRECT_SOLVE_CELLS}], be[${DIRECT_SOLVE_CELLS}], bs[${DIRECT_SOLVE_CELLS}], bn[${DIRECT_SOLVE_CELLS}];
  int n = N.x*N.y;
  for (int k=0;k<${DIRECT_SOLVE_CELLS};k++){ if (k>=n) break; ivec2 q = ivec2(k%N.x, k/N.x);
    x[k]=0.0; r[k]=texelFetch(tRhs,q,0).r*h*h;
    bw[k]=texelFetch(tBx,q,0).r; be[k]=texelFetch(tBx,q+ivec2(1,0),0).r; bs[k]=texelFetch(tBy,q,0).r; bn[k]=texelFetch(tBy,q+ivec2(0,1),0).r; }
  for (int it=0; it<60; it++) for (int k=0;k<${DIRECT_SOLVE_CELLS};k++){ if (k>=n) break;
    int i = k%N.x, j = k/N.x;
    float s = 0.0;
    if (i>0) s += bw[k]*x[k-1]; if (i<N.x-1) s += be[k]*x[k+1];
    if (j>0) s += bs[k]*x[k-N.x]; if (j<N.y-1) s += bn[k]*x[k+N.x];
    float xn = (s - r[k])/(bw[k]+be[k]+bs[k]+bn[k]);
    x[k] += sorOmega*(xn - x[k]); }
  float m = 0.0; for (int k=0;k<${DIRECT_SOLVE_CELLS};k++){ if (k>=n) break; m += x[k]; }
  o = vec4(x[c.y*N.x+c.x] - m/float(n),0,0,0); }`;

// Add the bilinearly interpolated coarse correction to the fine level.
SHADERS.prolong = HEADER + `
uniform sampler2D tPhi, tCoarse; uniform ivec2 Ncoarse;
float E(ivec2 c){ c = clamp(c, ivec2(0), Ncoarse-1); return texelFetch(tCoarse,c,0).r; }
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  ivec2 I = c/2; ivec2 s = ivec2((c.x&1)==0 ? -1 : 1, (c.y&1)==0 ? -1 : 1);
  float e = 0.5625*E(I) + 0.1875*(E(I+ivec2(s.x,0)) + E(I+ivec2(0,s.y))) + 0.0625*E(I+s);
  o = vec4(texelFetch(tPhi,c,0).r + e,0,0,0); }`;

// u = u* - β ∂φ/∂x  (and the same for v)
SHADERS.correctU = HEADER + `
uniform sampler2D tU, tPhi, tBx; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.x==0 || c.x==N.x) { o = vec4(0); return; }
  o = vec4(texelFetch(tU,c,0).r - texelFetch(tBx,c,0).r*(texelFetch(tPhi,c,0).r - texelFetch(tPhi,c-ivec2(1,0),0).r)/h,0,0,0); }`;
SHADERS.correctV = HEADER + `
uniform sampler2D tV, tPhi, tBy; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  if (c.y==0 || c.y==N.y) { o = vec4(0); return; }
  o = vec4(texelFetch(tV,c,0).r - texelFetch(tBy,c,0).r*(texelFetch(tPhi,c,0).r - texelFetch(tPhi,c-ivec2(0,1),0).r)/h,0,0,0); }`;
// Incremental pressure: P += φ / dtProj
SHADERS.addPressure = HEADER + `
uniform sampler2D tP, tPhi; uniform float scale; void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  o = vec4(texelFetch(tP,c,0).r + scale*texelFetch(tPhi,c,0).r,0,0,0); }`;

// ---------- diagnostics ----------
// Per cell: (F, kinetic energy, largest face speed, how far F is outside [0,1]),
// then summed (x, y) / maximised (z, w) over 4×4 blocks until one value remains.
SHADERS.stats = HEADER + `
uniform sampler2D tF, tU, tV; uniform float rho1, rho2;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy);
  float F = texelFetch(tF,c,0).r;
  float u = 0.5*(texelFetch(tU,c,0).r + texelFetch(tU,c+ivec2(1,0),0).r);
  float v = 0.5*(texelFetch(tV,c,0).r + texelFetch(tV,c+ivec2(0,1),0).r);
  float um = max(max(abs(texelFetch(tU,c,0).r),abs(texelFetch(tU,c+ivec2(1,0),0).r)), max(abs(texelFetch(tV,c,0).r),abs(texelFetch(tV,c+ivec2(0,1),0).r)));
  float Fc = clamp(F,0.0,1.0); float rho = Fc*rho1+(1.0-Fc)*rho2;
  o = vec4(F, 0.5*rho*(u*u+v*v)*h*h, um, max(-F, F-1.0)); }`;
SHADERS.reduce = HEADER + `
uniform sampler2D tIn; uniform ivec2 Nin;
void main(){ ivec2 c = ivec2(gl_FragCoord.xy)*4; vec4 a = vec4(0,0,0,-1e30);
  for (int y=0;y<4;y++) for (int x=0;x<4;x++){ ivec2 q = c+ivec2(x,y); if (q.x<Nin.x && q.y<Nin.y){ vec4 t = texelFetch(tIn,q,0); a.xy += t.xy; a.z = max(a.z,t.z); a.w = max(a.w,t.w);} }
  o = a; }`;

// Copy any texture into an RGBA one (readPixels can only read RGBA float targets).
SHADERS.copyRGBA = HEADER + `
uniform sampler2D tIn; void main(){ o = texelFetch(tIn, ivec2(gl_FragCoord.xy), 0); }`;

// ---------- drawing ----------
// Draws the tank in the lab frame: each pixel is mapped into tank coordinates, F is sampled
// bilinearly and the interface is anti-aliased over about one pixel.
// mode 0: liquids; 1: vorticity overlay; 2: speed overlay.
SHADERS.render = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D tF, tU, tV; uniform ivec2 N; uniform float h, L, Hs;
uniform vec2 res; uniform vec4 view;    // view = (x0, y0, metres per pixel, -)
uniform float X, th; uniform vec2 pivot; uniform int mode; uniform float wall;
out vec4 o;
float F(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tF,c,0).r; }
float Fbilinear(vec2 p){ vec2 q = p/h - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(F(i),F(i+ivec2(1,0)),f.x), mix(F(i+ivec2(0,1)),F(i+ivec2(1,1)),f.x), f.y); }
float U(ivec2 c){ c = clamp(c, ivec2(0), ivec2(N.x, N.y-1)); return texelFetch(tU,c,0).r; }
float V(ivec2 c){ c = clamp(c, ivec2(0), ivec2(N.x-1, N.y)); return texelFetch(tV,c,0).r; }
void main(){
  vec2 w = view.xy + gl_FragCoord.xy*view.z;            // lab coordinates (m), origin = pivot at rest
  vec2 d = w - vec2(X, 0.0);
  float c = cos(th), s = sin(th);
  vec2 b = vec2(c*d.x + s*d.y, -s*d.x + c*d.y) + pivot; // tank coordinates
  vec3 bg = mix(vec3(0.018,0.035,0.06), vec3(0.03,0.06,0.09), gl_FragCoord.y/res.y);
  float outside = max(max(-b.x, b.x-L), max(-b.y, b.y-Hs));
  if (outside > 0.0) {
    vec3 col = bg;
    if (outside < wall) col = vec3(0.55,0.66,0.74) * (0.8 + 0.2*smoothstep(0.0, wall, outside));   // tank wall
    o = vec4(col,1); return;
  }
  float f = Fbilinear(b);
  float fw = max(fwidth(f), 1e-4);
  float a = clamp((f-0.5)/fw + 0.5, 0.0, 1.0);
  float edge = 1.0 - smoothstep(0.5, 1.6, abs(f-0.5)/fw);
  // backlit lab tank: saturated blue dyed water under clear oil
  float yb = b.y/Hs;
  vec3 oil = mix(vec3(0.79,0.79,0.81), vec3(0.88,0.88,0.90), yb);
  vec3 water = mix(vec3(0.03,0.22,0.66), vec3(0.06,0.38,0.88), clamp(yb*1.6, 0.0, 1.0));
  vec3 col = mix(oil, water, a);
  float rim = 1.0 - smoothstep(0.5, 3.5, abs(f-0.5)/fw);
  col = mix(col, vec3(0.25,0.76,0.90), 0.55*rim*a);      // light cyan rim where the dyed layer is thin
  col = mix(col, vec3(0.10,0.16,0.22), 0.6*edge);        // thin dark refracting boundary
  if (mode > 0) {
    ivec2 k = ivec2(floor(b/h + 0.5));
    float vort = ((V(k) - V(k-ivec2(1,0))) - (U(k) - U(k-ivec2(0,1))))/h;
    ivec2 ic = ivec2(floor(b/h));
    float uc = 0.5*(U(ic)+U(ic+ivec2(1,0))), vc = 0.5*(V(ic)+V(ic+ivec2(0,1)));
    vec3 g = vec3(0.10,0.12,0.14);
    vec3 m;
    if (mode == 1) {
      float t = clamp(vort/30.0, -1.0, 1.0);
      m = t > 0.0 ? mix(g, vec3(1.0,0.35,0.2), sqrt(t)) : mix(g, vec3(0.2,0.75,1.0), sqrt(-t));
    } else {
      float t = clamp(length(vec2(uc,vc))/0.25, 0.0, 1.0);
      m = mix(vec3(0.05,0.05,0.12), vec3(0.95,0.9,0.4), sqrt(t));
    }
    col = mix(m, col, 0.18);
    col = mix(col, vec3(0.0), 0.6*edge);
  }
  o = vec4(pow(col, vec3(0.95)), 1);
}`;

Object.assign(SHADERS, ACRYLIC_SHADERS);

export const FULLSCREEN_TRIANGLE = `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0,0,1); }`;
