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

/** Light arriving at each texel from the lamp, traced back through the liquids (tank frame). */
const acLight = HEAD + `
uniform sampler2D tFs, tCols; uniform ivec2 N; uniform float h, L, Hs, th, time;
uniform vec2 lres; uniform float lampSigma, spread, boost, ripple, fill; uniform int rays;
out vec4 o;
const float N_WATER = 1.333;
const vec3 ABSORB = vec3(40.0, 12.0, 6.0);    // dye absorption (1/m): red is absorbed most
float F(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tFs,c,0).r; }
float Fb(vec2 p){ vec2 q = p/h - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(F(i),F(i+ivec2(1,0)),f.x), mix(F(i+ivec2(0,1)),F(i+ivec2(1,1)),f.x), f.y); }
vec2 gradF(vec2 p){ return vec2(Fb(p+vec2(h,0))-Fb(p-vec2(h,0)), Fb(p+vec2(0,h))-Fb(p-vec2(0,h))); }
vec2 band(float x){ return texelFetch(tCols, ivec2(clamp(int(x/h), 0, N.x-1), 0), 0).rg; }
float hash1(float n){ return fract(sin(n*127.1)*43758.5453); }
float noise1(float x){ float i = floor(x), f = fract(x); return mix(hash1(i), hash1(i+1.0), f*f*(3.0-2.0*f))*2.0 - 1.0; }
float hash2(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233)))*43758.5453); }
// the lamp: a small soft source straight above the tank; dir points towards it, in the lab frame
float lamp(vec2 dir){ float a = atan(dir.x, dir.y); return exp(-a*a/(2.0*lampSigma*lampSigma)); }

// returns the light from the lamp along this ray, and in sky the light from a broad, even sky
vec3 trace(vec2 p, vec2 d, out vec3 sky){
  sky = vec3(0.0);
  float nOil = N_WATER + boost*(1.47 - N_WATER);
  p += d*h*hash2(p + d);                      // jitter the start to hide stepping patterns
  bool water = Fb(p) > 0.5;
  float inWater = 0.0, T = 1.0;               // path length in water; Fresnel transmission
  for (int i = 0; i < 400; i++) {
    vec2 bd = band(p.x);
    if (!water && p.y > bd.y && d.y > 0.0) {             // nothing but oil above: straight to the lid
      p += d*((Hs - 1e-6 - p.y)/d.y);
      if (p.x <= 0.0 || p.x >= L) return vec3(0.0);
    } else if (water && p.y < bd.x - h && d.y > 0.0) {   // nothing but water up to the band: jump
      float s = (bd.x - p.y)/d.y;
      vec2 q = p + d*s;
      if (q.x <= 0.0 || q.x >= L) return vec3(0.0);
      inWater += s; p = q;
    }
    float f0 = Fb(p);
    float ds = abs(f0 - 0.5) > 0.49 ? 1.5*h : 0.5*h;
    vec2 q = p + d*ds;
    if (q.y >= Hs) {                                     // out through the flat lid into air
      if (water) inWater += (Hs - p.y)/max(d.y, 1e-3);
      float sx = (water ? N_WATER : nOil)*d.x;
      if (abs(sx) >= 1.0) return vec3(0.0);              // totally reflected at the lid
      vec2 air = vec2(sx, sqrt(1.0 - sx*sx));
      float c = cos(th), s = sin(th);
      sky = T*exp(-ABSORB*inWater);
      return sky*lamp(vec2(c*air.x - s*air.y, s*air.x + c*air.y));
    }
    if (q.x <= 0.0 || q.x >= L || q.y <= 0.0) return vec3(0.0);   // into a wall or the floor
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
        float n1 = toWater ? nOil : N_WATER, n2 = toWater ? N_WATER : nOil;
        vec2 nn = dot(d, nrm) < 0.0 ? nrm : -nrm;
        vec2 r = refract(d, nn, n1/n2);
        float R0 = (n1 - n2)/(n1 + n2); R0 *= R0;
        float Rf = R0 + (1.0 - R0)*pow(1.0 + dot(d, nn), 5.0);
        if (dot(r, r) < 1e-6) d = reflect(d, nn);        // total internal reflection
        else { d = normalize(r); T *= 1.0 - Rf; water = toWater; }
        p = x + d*1e-4;
        continue;
      }
      water = f1 > 0.5;
    }
    p = q;
  }
  return vec3(0.0);
}

void main(){
  vec2 p = gl_FragCoord.xy/lres*vec2(L, Hs);
  float c = cos(th), s = sin(th), jit = hash2(p*7.31);
  vec3 acc = vec3(0.0), skyAcc = vec3(0.0), sky;
  for (int k = 0; k < 128; k++) {
    if (k >= rays) break;
    float a = spread*((float(k) + jit)/float(rays)*2.0 - 1.0);   // fan of directions round lab "up"
    acc += trace(p, vec2(c*sin(a) + s*cos(a), -s*sin(a) + c*cos(a)), sky);
    skyAcc += sky;
  }
  // lamp normalised so that light through a clear lid is about 1; the sky fills the shadows
  vec3 lampLight = acc/float(rays)*(2.0*spread)/(2.5066*lampSigma)*1.4;
  o = vec4(mix(lampLight, skyAcc/float(rays), fill), 1.0);
}`;

/** One direction of a separable Gaussian blur. */
const acSoften = HEAD + `
uniform sampler2D tSrc; uniform ivec2 dir, sres; uniform float sigma;
out vec4 o;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = vec4(0.0); float ws = 0.0;
  for (int i = -3; i <= 3; i++) {
    float w = exp(-float(i*i)/(2.0*sigma*sigma));
    s += w*texelFetch(tSrc, clamp(c + dir*i, ivec2(0), sres-1), 0); ws += w;
  }
  o = s/ws;
}`;

/** The picture: acrylic block, translucent water, clear oil, on a grey (bgMode 0) or dark (1) backdrop. */
const acShade = HEAD + `
uniform sampler2D tF, tLight; uniform ivec2 N; uniform float h, L, Hs;
uniform vec2 res, lres; uniform vec4 view; uniform float X, th; uniform vec2 pivot;
uniform float wall, shafts, scatter, floorY; uniform int bgMode;
out vec4 o;
float F(ivec2 c){ c = clamp(c, ivec2(0), N-1); return texelFetch(tF,c,0).r; }
float Fb(vec2 p){ vec2 q = p/h - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(F(i),F(i+ivec2(1,0)),f.x), mix(F(i+ivec2(0,1)),F(i+ivec2(1,1)),f.x), f.y); }
vec3 Lt(ivec2 c){ c = clamp(c, ivec2(0), ivec2(lres)-1); return texelFetch(tLight,c,0).rgb; }
vec3 light(vec2 p){ vec2 q = p/vec2(L,Hs)*lres - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = q - vec2(i);
  return mix(mix(Lt(i),Lt(i+ivec2(1,0)),f.x), mix(Lt(i+ivec2(0,1)),Lt(i+ivec2(1,1)),f.x), f.y); }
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
    if (xb > 0.0 && xb < L) {
      float sp = 0.25*dd;                                 // the light spreads as it travels
      vec3 Lb = vec3(0.0); float ws = 0.0;
      for (int k = -3; k <= 3; k++) { float wk = exp(-float(k*k)/4.0); Lb += wk*light(vec2(xb + float(k)*sp, 1.5*h)); ws += wk; }
      Lb /= ws;
      float edge = smoothstep(0.0, 0.01*L, xb)*smoothstep(0.0, 0.01*L, L - xb);
      fl += Lb*vec3(0.15,0.62,1.0)*(dark ? 0.55 : 0.45)*exp(-dd/(0.05*L))*edge;
    }
    bg = mix(bg, fl, smoothstep(0.0, 1.5*px, dd));
  }
  vec3 col = bg;
  if (b.x > -wall && b.x < L + wall && b.y > -wall && b.y < Hs + wall) {
    if (b.y < 0.0 || b.y > Hs || b.x < 0.0 || b.x > L) {   // clear acrylic walls with bright edges
      float t = max(max(-b.y, b.y - Hs), max(-b.x, b.x - L));
      col = bg*0.94 + vec3(0.9,0.95,1.0)*(0.35*exp(-(wall - t)/px) + 0.2*exp(-t/px))*(dark ? 0.5 : 1.0);
      if (b.y < 0.0 && b.x > 0.0 && b.x < L) col = mix(col, col*vec3(0.35,0.75,1.0), 0.5);  // water tints the base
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

export const ACRYLIC_SHADERS: Record<string, string> = { acSmooth, acColumns, acLight, acSoften, acShade };
