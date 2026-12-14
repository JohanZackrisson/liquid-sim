// Minimal WebGL2 helper: compile the shaders, make float textures, and run a shader over
// every pixel of a texture.

import { SHADERS, FULLSCREEN_TRIANGLE } from './shaders';

/** A float texture with its own framebuffer, so it can be both read and rendered into. */
export interface Texture {
  tex: WebGLTexture;
  fb: WebGLFramebuffer;
  w: number;
  h: number;
  format: 'R' | 'RGBA' | 'R16F';
}

export type UniformValue = number | number[] | Texture;
export type Uniforms = Record<string, UniformValue>;

interface Program {
  program: WebGLProgram;
  uniforms: Record<string, { loc: WebGLUniformLocation; type: number }>;
}

export class GLKernels {
  readonly gl: WebGL2RenderingContext;
  private readonly vao: WebGLVertexArrayObject;
  private readonly vertexShader: WebGLShader;
  private readonly programs: Record<string, Program> = {};
  private readonly rgbaCopies: Record<string, Texture> = {};
  /** called on every run(); used by the profiler to count passes */
  onRun: (() => void) | null = null;

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float not supported');
    this.vao = gl.createVertexArray()!;
    this.vertexShader = this.compile(gl.VERTEX_SHADER, FULLSCREEN_TRIANGLE);
    for (const name in SHADERS) this.addProgram(name, SHADERS[name]);
  }

  private compile(type: number, src: string): WebGLShader {
    const gl = this.gl, s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const numbered = src.split('\n').map((l, i) => (i + 1) + ': ' + l).join('\n');
      throw new Error('shader: ' + gl.getShaderInfoLog(s) + '\n' + numbered);
    }
    return s;
  }

  private addProgram(name: string, fragmentSrc: string): void {
    const gl = this.gl, p = gl.createProgram()!;
    gl.attachShader(p, this.vertexShader);
    gl.attachShader(p, this.compile(gl.FRAGMENT_SHADER, fragmentSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('link ' + name + ': ' + gl.getProgramInfoLog(p));
    const uniforms: Program['uniforms'] = {};
    const n: number = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let k = 0; k < n; k++) {
      const info = gl.getActiveUniform(p, k)!;
      uniforms[info.name.replace(/\[0\]$/, '')] = { loc: gl.getUniformLocation(p, info.name)!, type: info.type };
    }
    this.programs[name] = { program: p, uniforms };
  }

  /** R16F is a half-float texture read with linear filtering (WebGL2 can always filter it). */
  texture(w: number, h: number, format: 'R' | 'RGBA' | 'R16F' = 'R'): Texture {
    const gl = this.gl, tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const rgba = format === 'RGBA', half = format === 'R16F', filter = half ? gl.LINEAR : gl.NEAREST;
    gl.texImage2D(gl.TEXTURE_2D, 0, rgba ? gl.RGBA32F : half ? gl.R16F : gl.R32F, w, h, 0, rgba ? gl.RGBA : gl.RED, half ? gl.HALF_FLOAT : gl.FLOAT, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter],
                          [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) {
      gl.texParameteri(gl.TEXTURE_2D, k, v);
    }
    const fb = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer incomplete ' + status);
    return { tex, fb, w, h, format };
  }

  deleteTexture(T: Texture): void {
    this.gl.deleteTexture(T.tex);
    this.gl.deleteFramebuffer(T.fb);
  }

  upload(T: Texture, data: Float32Array): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, T.tex);
    if (T.format === 'R16F') throw new Error('upload: R16F textures are written by shaders only');
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, T.w, T.h, T.format === 'R' ? gl.RED : gl.RGBA, gl.FLOAT, data);
  }

  clear(T: Texture): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.fb);
    gl.viewport(0, 0, T.w, T.h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  /**
   * Run shader `name` over every pixel of `target` (null = the canvas). Uniforms the shader
   * does not declare are ignored; textures are bound to consecutive texture units.
   */
  run(name: string, target: Texture | null, uniforms: Uniforms): void {
    const gl = this.gl, P = this.programs[name];
    this.onRun?.();
    gl.useProgram(P.program);
    if (target) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
      gl.viewport(0, 0, target.w, target.h);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    }
    let unit = 0;
    for (const key in uniforms) {
      const u = P.uniforms[key];
      if (!u) continue;
      const v = uniforms[key];
      switch (u.type) {
        case gl.SAMPLER_2D:
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, (v as Texture).tex);
          gl.uniform1i(u.loc, unit++);
          break;
        case gl.FLOAT: gl.uniform1f(u.loc, v as number); break;
        case gl.FLOAT_VEC2: gl.uniform2fv(u.loc, v as number[]); break;
        case gl.FLOAT_VEC4: gl.uniform4fv(u.loc, v as number[]); break;
        case gl.INT: gl.uniform1i(u.loc, v as number); break;
        case gl.INT_VEC2: gl.uniform2iv(u.loc, v as number[]); break;
        default: throw new Error(name + ': unsupported uniform type for ' + key);
      }
    }
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Read a texture back as RGBA floats (waits for the GPU). */
  read(T: Texture): Float32Array {
    const gl = this.gl;
    let src = T;
    if (T.format !== 'RGBA') {   // readPixels can only read RGBA float targets
      const key = T.w + 'x' + T.h;
      src = this.rgbaCopies[key] ??= this.texture(T.w, T.h, 'RGBA');
      this.run('copyRGBA', src, { N: [T.w, T.h], tIn: T });
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, src.fb);
    const out = new Float32Array(src.w * src.h * 4);
    gl.readPixels(0, 0, src.w, src.h, gl.RGBA, gl.FLOAT, out);
    return out;
  }
}
