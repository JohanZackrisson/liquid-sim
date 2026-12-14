// GLSL for the "acrylic" look (see ../acrylic.ts for the method). Each entry is a fragment
// shader run over every texel of its target, like the solver's own kernels.

const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
`;

/** Volume fraction lightly smoothed (5×5 Gaussian), so boundary normals are not stair-stepped. */
const acSmooth = HEAD + `
uniform sampler2D tF; uniform ivec2 N;
out vec4 o;
float F(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tF,c,0).r; }
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float s = 0.0, ws = 0.0;
  for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
    float w = exp(-float(i*i + j*j)/2.0);
    s += w*F(c + ivec2(i,j)); ws += w;
  }
  o = vec4(s/ws, 0, 0, 1);
}`;

/**
 * Per column (an nx × 1 target): r = bottom of the band where the liquids mix, g = its top, both
 * taken over ±6 neighbouring columns so that slanted rays stay inside the bounds.
 */
const acColumns = HEAD + `
uniform sampler2D tFs; uniform ivec2 N; uniform float h;
out vec4 o;
void main(){
  int i0 = int(gl_FragCoord.x);
  float lo = 1e9, hi = -1e9;
  for (int di = -6; di <= 6; di++) {
    int i = clamp(i0 + di, 0, N.x-1);
    for (int j = 0; j < 4096; j++) {
      if (j >= N.y) break;
      float f = texelFetch(tFs, ivec2(i, j), 0).r;
      float y = (float(j) + 0.5)*h;
      if (f < 0.98) lo = min(lo, y - 2.0*h);
      if (f > 0.02) hi = max(hi, y + 2.0*h);
    }
  }
  o = vec4(lo, hi, 0, 1);
}`;

/**
 * How far a ray can step without meeting the boundary between the liquids. Between cell centres
 * the volume fraction is interpolated from the four nearest cells, so the boundary (Fs = ½) can
 * only pass within half a cell of a cell whose 3×3 neighbourhood holds values on both sides of ½.
 * Stage 0 gives, along each row, the distance in cells to the nearest such cell (capped at 17); 
 * stage 1 turns that into the Chebyshev distance D, so that a ray in a cell with D ≥ 2 can move
 * (D − 1) cells in any direction without crossing the boundary. Stage 1 also copies the column's
 * mixing band (acColumns) into g and b, so that the ray reads both with one fetch.
 */
const acDist = HEAD + `
uniform sampler2D tSrc, tCols; uniform ivec2 N; uniform int stage;
out vec4 o;
const int R = 16;
float F(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tSrc,c,0).r; }
// lowest and highest value in cells (x, y−1 … y+1)
vec2 column3(int x, int y){
  float a = F(ivec2(x, y-1)), b = F(ivec2(x, y)), c = F(ivec2(x, y+1));
  return vec2(min(min(a, b), c), max(max(a, b), c));
}
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  float best = float(R + 1);
  if (stage == 0) {
    vec2 a = column3(c.x - R - 1, c.y), b = column3(c.x - R, c.y);
    for (int k = -R; k <= R; k++) {
      vec2 n = column3(c.x + k + 1, c.y);
      if (min(min(a.x, b.x), n.x) <= 0.5 && max(max(a.y, b.y), n.y) >= 0.5) best = min(best, float(abs(k)));
      a = b; b = n;
    }
    o = vec4(best, 0, 0, 1);
    return;
  }
  for (int k = -R; k <= R; k++) {
    ivec2 q = c + ivec2(0, k);
    if (q.y < 0 || q.y >= N.y) continue;
    best = min(best, max(float(abs(k)), texelFetch(tSrc, q, 0).r));
  }
  o = vec4(best, texelFetch(tCols, ivec2(c.x, 0), 0).rg, 1);
}`;

/**
 * Light arriving at each texel from the lamp, traced back through the liquids (tank frame). Rows
 * from lres.y up hold the floor under the tank instead (see ../acrylic.ts).
 */
const acLight = HEAD + `
uniform sampler2D tFs, tStep, tFloor; uniform ivec2 N; uniform float h, L, Hs, th, time, W;
uniform vec2 lres; uniform float lampSigma, spread, boost, ripple, fill; uniform int rays;
uniform int floorRows, floorRays; uniform float floorDepth, floorMargin, floorSpread;
uniform int tableMode;    // 1: this pass fills the floor table (see floorTableEntry)
uniform vec2 fres;        // floor table size
out vec4 o;
const float N_WATER = 1.333, N_ACRYLIC = 1.49;
const vec3 ABSORB = vec3(40.0, 12.0, 6.0);    // dye absorption (1/m): red is absorbed most
// tFs is filtered by the texture unit (a half-float texture, clamped at the edges)
float Fb(vec2 p){ return textureLod(tFs, p/(h*vec2(N)), 0.0).r; }
vec2 gradF(vec2 p){ return vec2(Fb(p+vec2(h,0))-Fb(p-vec2(h,0)), Fb(p+vec2(0,h))-Fb(p-vec2(0,h))); }
// r: how far the ray may step, in cells; gb: the mixing band of the column (see acDist)
vec4 stepInfo(vec2 p){ return texelFetch(tStep, clamp(ivec2(p/h), ivec2(0), N-1), 0); }
float hash1(float n){ return fract(sin(n*127.1)*43758.5453); }
float noise1(float x){ float i = floor(x), f = fract(x); return mix(hash1(i), hash1(i+1.0), f*f*(3.0-2.0*f))*2.0 - 1.0; }
float hash2(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233)))*43758.5453); }
// the lamp: a small soft source straight above the tank; dir points towards it, in the lab frame
float lamp(vec2 dir){ float a = atan(dir.x, dir.y); return exp(-a*a/(2.0*lampSigma*lampSigma)); }
vec2 toLab(vec2 v){ float c = cos(th), s = sin(th); return vec2(c*v.x - s*v.y, s*v.x + c*v.y); }
float nOil(){ return N_WATER + boost*(1.47 - N_WATER); }
// unpolarised Fresnel reflectance from index n1 into n2, si = sine of the angle of incidence
float fresnel(float si, float n1, float n2){
  float st = si*n1/n2;
  if (st >= 1.0) return 1.0;
  float ci = sqrt(max(1.0 - si*si, 0.0)), ct = sqrt(1.0 - st*st);
  float rs = (n1*ci - n2*ct)/(n1*ci + n2*ct), rp = (n1*ct - n2*ci)/(n1*ct + n2*ci);
  return 0.5*(rs*rs + rp*rp);
}
// share of the light that crosses an acrylic wall between a medium of index n and air, for
// u = n·sin(angle to the wall's normal), which Snell's law keeps the same in all three media.
// Both faces reflect, and the light bounces between them: T = T1·T2/(1 − R1·R2).
float slab(float u, float n){
  if (abs(u) >= 1.0) return 0.0;
  float R1 = fresnel(abs(u)/n, n, N_ACRYLIC), R2 = fresnel(abs(u)/N_ACRYLIC, N_ACRYLIC, 1.0);
  return (1.0 - R1)*(1.0 - R2)/(1.0 - R1*R2);
}

// Light from the lamp along this ray (and in sky the light from a broad, even sky above). At the
// acrylic the part that gets through to the air is counted, and the reflected rest traced on.
vec3 trace(vec2 p, vec2 d, out vec3 sky){
  vec3 lit = vec3(0.0); sky = vec3(0.0);
  float no = nOil();
  p += d*h*hash2(p + d);                      // jitter the start to hide stepping patterns
  p = clamp(p, vec2(1e-5), vec2(L, Hs) - 1e-5);
  float f0 = Fb(p);                           // the volume fraction at p, kept up to date
  bool water = f0 > 0.5;
  float inWater = 0.0, T = 1.0;               // path length in water; share of the light left
  int hits = 0;                               // times it has met the acrylic
  // (the old fixed step of half a cell near the boundary took up to 400 steps; skipping clear liquid
  // covers the same path in far fewer, and the rare longer paths, rays trapped by total internal
  // reflection, carry next to no light out)
  for (int i = 0; i < 150; i++) {
    vec4 S = stepInfo(p);
    if (!water && p.y > S.b && d.y > 0.0) {              // nothing but oil above: straight to the lid
      float s = (Hs - 1e-6 - p.y)/d.y;
      float x = p.x + d.x*s;
      if (x > 0.0 && x < L) { p.y = Hs - 1e-6; p.x = x; f0 = Fb(p); S = stepInfo(p); }
    } else if (water && p.y < S.g - h && d.y > 0.0) {    // nothing but water up to the band: jump
      float s = (S.g - p.y)/d.y;
      vec2 q = p + d*s;
      if (q.x > 0.0 && q.x < L) { inWater += s; p = q; f0 = Fb(p); S = stepInfo(p); }
    }
    // as far as the boundary allows: past clear liquid (see acDist), and close to it as far as
    // the volume fraction can change, given that the 5×5 smoothing (acSmooth) lets it change by
    // at most 0.403 from one cell to the next; but at least half a cell, as before
    float ds = max(max(0.5, S.r - 1.0), abs(f0 - 0.5)/(0.45*(abs(d.x) + abs(d.y))))*h;
    vec2 q = p + d*ds;
    if (q.x <= 0.0 || q.x >= L || q.y <= 0.0 || q.y >= Hs) {   // reaches the acrylic
      float tx = d.x > 0.0 ? (L - p.x)/d.x : d.x < 0.0 ? -p.x/d.x : 1e9;
      float ty = d.y > 0.0 ? (Hs - p.y)/d.y : d.y < 0.0 ? -p.y/d.y : 1e9;
      bool side = tx < ty;
      float t = max(min(tx, ty), 0.0);
      if (water) inWater += t;
      p += d*t;
      float n = water ? N_WATER : no;
      float u = n*(side ? d.y : d.x);                    // conserved along the wall
      float Tw = slab(u, n);
      if (Tw > 0.0) {
        float co = sqrt(1.0 - u*u);
        vec2 air = side ? vec2(sign(d.x)*co, u) : vec2(u, sign(d.y)*co);
        vec2 lab = toLab(air);
        vec3 e = T*Tw*exp(-ABSORB*inWater);
        if (lab.y > 0.0) { lit += e*lamp(lab); sky += e; }   // below the tank is the dark floor
      }
      T *= 1.0 - Tw;
      if (T < 0.1 || ++hits >= 4) break;  // weak or many-times reflected light is not worth tracing
      if (side) d.x = -d.x; else d.y = -d.y;
      p = clamp(p, vec2(1e-5), vec2(L, Hs) - 1e-5);
      f0 = Fb(p);
      continue;
    }
    float f1 = Fb(q);
    if (water) inWater += ds;
    if ((f0 - 0.5)*(f1 - 0.5) < 0.0) {                   // crossed the boundary between p and q
      vec2 x = p + d*ds*(0.5 - f0)/(f1 - f0);
      vec2 g = gradF(x);
      if (dot(g, g) > 1e-12) {
        vec2 nrm = normalize(g);                         // points into the water
        vec2 tng = vec2(-nrm.y, nrm.x);
        float rp = noise1(x.x*90.0 + time*1.3)*0.55 + noise1(x.x*210.0 - time*2.1 + 17.0)*0.3
                 + noise1(x.x*470.0 + time*3.7 + 41.0)*0.15;
        nrm = normalize(nrm + tng*ripple*rp);            // unresolved capillary ripples
        bool toWater = f1 > f0;
        float n1 = toWater ? no : N_WATER, n2 = toWater ? N_WATER : no;
        vec2 nn = dot(d, nrm) < 0.0 ? nrm : -nrm;
        vec2 r = refract(d, nn, n1/n2);
        float R0 = (n1 - n2)/(n1 + n2); R0 *= R0;
        float Rf = R0 + (1.0 - R0)*pow(1.0 + dot(d, nn), 5.0);
        if (dot(r, r) < 1e-6) d = reflect(d, nn);        // total internal reflection
        else { d = normalize(r); T *= 1.0 - Rf; water = toWater; }
        p = x + d*1e-4;
        f0 = Fb(p);
        continue;
      }
      water = f1 > 0.5;
    }
    p = q; f0 = f1;
  }
  return lit;
}

// a direction at angle a from lab "up", in the tank frame
vec2 fromUp(float a){ float c = cos(th), s = sin(th); return vec2(c*sin(a) + s*cos(a), -s*sin(a) + c*cos(a)); }

// lamp light (the sky's share mixed in) per unit of a ray's own light, as in main
float lampNorm(float spreadA){ return (1.0 - fill)*(2.0*spreadA)/(2.5066*lampSigma)*1.4; }

// The floor table: for a point xb along the inner face of the base and a ray that left the floor
// at lab angle a (row), the light that ray brings down out of the tank, through the base (Tb), with
// the sky's share mixed in. Every floor point looks it up instead of tracing its own rays.
vec3 floorTableEntry(float xb, float a){
  vec2 dir = fromUp(a);
  if (dir.y <= 0.05) return vec3(0.0);
  float u = dir.x;
  float n = Fb(vec2(xb, 0.5*h)) > 0.5 ? N_WATER : nOil();
  float Tb = slab(u, n), sl = u/n;
  vec3 sky, l = trace(vec2(xb, 1e-4), vec2(sl, sqrt(1.0 - sl*sl)), sky);
  return Tb*(lampNorm(floorSpread)*l + fill*sky);
}
vec3 Ftab(ivec2 c){ c = clamp(c, ivec2(0), ivec2(fres) - 1); return texelFetch(tFloor, c, 0).rgb; }
vec3 floorTable(float x0, float a){
  vec2 q = vec2(x0/L, (a/floorSpread + 1.0)*0.5)*fres - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(Ftab(i),Ftab(i+ivec2(1,0)),f.x), mix(Ftab(i+ivec2(0,1)),Ftab(i+ivec2(1,1)),f.x), f.y); }

// light on the floor at x (tank frame, along the base), z below the base's outer face (lab vertical)
vec3 floorLight(float xb, float z, float jit){
  vec2 up = fromUp(0.0);
  vec2 P = vec2(xb, -W) - z*up;
  vec3 acc = vec3(0.0); float cs = 0.0;
  for (int k = 0; k < 256; k++) {
    if (k >= floorRays) break;
    float a = floorSpread*((float(k) + jit)/float(floorRays)*2.0 - 1.0);
    vec2 dir = fromUp(a);                                  // from the floor up towards the base, in air
    float wt = cos(a); cs += wt;                           // light at a slant is spread over more floor
    if (dir.y <= 0.05) continue;
    float t = (-W - P.y)/dir.y;
    float u = dir.x, sa = u/N_ACRYLIC;
    float x0 = P.x + t*dir.x + W*sa/sqrt(1.0 - sa*sa);   // where it comes out of the base into the tank
    if (x0 > 0.0 && x0 < L) {                              // up through the base into the liquids
      acc += wt*floorTable(x0, a);
    } else if (x0 > -W && x0 < L + W) {                    // into the bottom of a side wall
      // carried up the wall by total internal reflection (the wall is tall, so the light leaves
      // through its top face as often tilted one way as the other)
      float Ta = slab(u, 1.0), Tt = Ta*Ta;
      float co = sqrt(1.0 - u*u);
      float l = 0.5*(lamp(toLab(vec2(u, co))) + lamp(toLab(vec2(-u, co))));
      acc += wt*Tt*vec3(lampNorm(floorSpread)*l + fill);
    }
  }
  return acc/cs;
}

void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  if (tableMode == 1) {                                   // the floor table
    float xb = gl_FragCoord.x/fres.x*L, a = floorSpread*(gl_FragCoord.y/fres.y*2.0 - 1.0);
    o = vec4(floorTableEntry(xb, a), 1.0);
    return;
  }
  if (c.y >= int(lres.y)) {                                // a floor row
    float fx = (gl_FragCoord.x/lres.x)*(L + 2.0*floorMargin*L) - floorMargin*L;
    float z = (float(c.y - int(lres.y)) + 0.5)/float(floorRows)*floorDepth*L;
    o = vec4(floorLight(fx, z, hash2(gl_FragCoord.xy*3.17)), 1.0);
    return;
  }
  vec2 p = gl_FragCoord.xy/lres*vec2(L, Hs);
  float jit = hash2(p*7.31);
  vec3 acc = vec3(0.0), skyAcc = vec3(0.0), sky;
  for (int k = 0; k < 128; k++) {
    if (k >= rays) break;
    float a = spread*((float(k) + jit)/float(rays)*2.0 - 1.0);   // fan of directions round lab "up"
    acc += trace(p, fromUp(a), sky);
    skyAcc += sky;
  }
  // lamp normalised so that light through a clear lid is about 1; the sky fills the shadows
  vec3 lampLight = acc/float(rays)*(2.0*spread)/(2.5066*lampSigma)*1.4;
  o = vec4(mix(lampLight, skyAcc/float(rays), fill), 1.0);
}`;

/** One direction of a separable Gaussian blur; rows below split (the tank) and the rest (the floor) kept apart. */
const acSoften = HEAD + `
uniform sampler2D tSrc; uniform ivec2 dir, sres; uniform float sigma; uniform int split;
out vec4 o;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  ivec2 lo = ivec2(0, c.y < split ? 0 : split), hi = ivec2(sres.x - 1, c.y < split ? split - 1 : sres.y - 1);
  vec4 s = vec4(0.0); float ws = 0.0;
  for (int i = -3; i <= 3; i++) {
    float w = exp(-float(i*i)/(2.0*sigma*sigma));
    s += w*texelFetch(tSrc, clamp(c + dir*i, lo, hi), 0); ws += w;
  }
  o = s/ws;
}`;

/** The picture: acrylic block, translucent water, clear oil, on a grey (bgMode 0) or dark (1) backdrop. */
const acShade = HEAD + `
uniform sampler2D tF, tLight; uniform ivec2 N; uniform float h, L, Hs;
uniform vec2 res, lres; uniform vec4 view; uniform float X, th; uniform vec2 pivot;
uniform float wall, shafts, scatter, floorY; uniform int bgMode;
uniform int floorRows; uniform float floorDepth, floorMargin;
out vec4 o;
float F(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tF,c,0).r; }
float Fb(vec2 p){ vec2 q = p/h - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(F(i),F(i+ivec2(1,0)),f.x), mix(F(i+ivec2(0,1)),F(i+ivec2(1,1)),f.x), f.y); }
vec3 Lt(ivec2 c){ c = clamp(c, ivec2(0), ivec2(lres)-1); return texelFetch(tLight,c,0).rgb; }
vec3 light(vec2 p){ vec2 q = p/vec2(L,Hs)*lres - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(Lt(i),Lt(i+ivec2(1,0)),f.x), mix(Lt(i+ivec2(0,1)),Lt(i+ivec2(1,1)),f.x), f.y); }
// the floor rows: x along the base (tank frame), z the drop below it
vec3 Ft(ivec2 c){ c = clamp(c, ivec2(0), ivec2(int(lres.x) - 1, floorRows - 1)); return texelFetch(tLight, c + ivec2(0, int(lres.y)), 0).rgb; }
vec3 floorAt(float x, float z){
  vec2 q = vec2((x + floorMargin*L)/(L + 2.0*floorMargin*L)*lres.x, z/(floorDepth*L)*float(floorRows)) - 0.5;
  ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(Ft(i),Ft(i+ivec2(1,0)),f.x), mix(Ft(i+ivec2(0,1)),Ft(i+ivec2(1,1)),f.x), f.y); }
vec3 backdrop(vec2 w){
  float yv = gl_FragCoord.y/res.y;
  if (bgMode == 0) {   // soft grey studio sweep
    vec2 e = w/vec2(1.0, 0.5)/max(L, 0.2);
    return mix(vec3(0.46,0.47,0.46), vec3(0.62,0.63,0.62), yv)*(1.0 - 0.25*dot(e, e));
  }
  return mix(vec3(0.018,0.035,0.06), vec3(0.03,0.06,0.09), yv);
}
void main(){
  vec2 w = view.xy + gl_FragCoord.xy*view.z, d = w - vec2(X, 0.0);
  float c = cos(th), s = sin(th), px = view.z;
  vec2 b = vec2(c*d.x + s*d.y, -s*d.x + c*d.y) + pivot;   // tank coordinates
  vec3 bg = backdrop(w);
  bool dark = bgMode == 1;
  if (w.y < floorY) {   // a flat floor below the tank, lit by the lamp light that came out through its base
    float dd = floorY - w.y;                              // distance towards the viewer (foreshortened)
    vec3 fl = bg*(dark ? 0.55 : 0.80);
    vec2 q = vec2(c*(w.x - X) + s*floorY, -s*(w.x - X) + c*floorY) + pivot;
    float xb = q.x - q.y/c*s;                             // the point of the base straight above
    // the light leaves the base heading down and a little towards the viewer: a floor point dd
    // nearer the viewer is lit by light that has dropped 2·dd below the base
    fl += floorAt(xb, 2.0*dd)*vec3(0.45,0.80,1.0)*(dark ? 0.55 : 0.45)*exp(-dd/(0.05*L));
    bg = mix(bg, fl, smoothstep(0.0, 1.5*px, dd));
  }
  vec3 col = bg;
  if (b.x > -wall && b.x < L + wall && b.y > -wall && b.y < Hs + wall) {
    if (b.y < 0.0 || b.y > Hs || b.x < 0.0 || b.x > L) {   // the clear acrylic walls
      // the acrylic shows the light travelling through it, scattered a little in its body and
      // most at its edges: lamp light through the lid, the light that reaches the base, and in
      // the side walls the lamp light that entered their top faces and is held in by total
      // internal reflection (about 92% gets in at near-normal incidence)
      float t = max(max(-b.y, b.y - Hs), max(-b.x, b.x - L));
      vec3 flux = b.x < 0.0 || b.x > L ? vec3(0.92)
                : b.y > Hs ? light(vec2(b.x, Hs - h)) : light(vec2(b.x, 1.5*h));
      col = bg*0.94 + flux*vec3(0.9,0.95,1.0)*(0.05 + 0.35*exp(-(wall - t)/px) + 0.2*exp(-t/px))*(dark ? 0.5 : 1.0);
    } else {
      float f = Fb(b), fw = max(fwidth(f), 1e-4);
      float a = smoothstep(-0.9, 0.9, (f - 0.5)/fw);
      vec3 I = light(b);
      vec3 Tw = vec3(0.16,0.60,0.95)*(0.95 + 0.08*b.y/Hs);       // transmission through the dyed water
      vec3 water = bg*Tw*mix(vec3(1.0), I, shafts) + I*vec3(0.06,0.32,0.75)*scatter;
      if (!dark) water += vec3(0.01,0.05,0.10);
      vec3 oil = bg*vec3(0.985,0.985,0.975);
      col = mix(oil, water, a);
      // meniscus: a thin bright line on the water side of the boundary, a faint dark one above it
      float dist = (f - 0.5)/fw, e = 1.5*h;
      vec2 g = vec2(Fb(b+vec2(e,0)) - Fb(b-vec2(e,0)), Fb(b+vec2(0,e)) - Fb(b-vec2(0,e)));
      float up = g.y/max(length(g), 1e-6);
      col += vec3(0.75,0.92,1.0)*exp(-(dist - 1.0)*(dist - 1.0)/0.9)*(0.45 + 0.35*up)*(dark ? 0.6 : 0.8);
      col *= 1.0 - 0.18*exp(-(dist + 1.2)*(dist + 1.2)/0.8);
      // light caught by the inner top and bottom edges of the acrylic
      col += vec3(0.10*exp(-(Hs - b.y)/(1.5*px)) + 0.06*exp(-b.y/(1.5*px)));
    }
  }
  col = col/(1.0 + 0.15*col);
  o = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0/1.15)), 1);
}`;

export const ACRYLIC_SHADERS: Record<string, string> = { acSmooth, acColumns, acDist, acLight, acSoften, acShade };
