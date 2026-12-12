// Runs a longer numerical experiment in headless Chrome and prints its results (the pass/fail
// tests are in tests/ and run with `npm test`).
//
//   npm run experiment -- <name> [--engine webgl|webgpu] [NAME=value ...]
//
// <name> is a file in experiments/ (e.g. wave-period). It is the body of an async function that gets
//   make(opts)  -> a new solver on the chosen engine (await it)
//   ARGS        -> the NAME=value pairs from the command line (numbers parsed)
//   LiquidSim   -> everything src/sim exports
//   snapshot(sim) -> PNG data URL of the interface (await it)
// and returns a JSON-able result. Any { images: { name: dataURL } } are saved to experiments/out/.
//
// Uses the installed Google Chrome through Playwright (set CHROME to use another browser
// executable). Without a real GPU, Chrome falls back to SwiftShader (CPU): slow, same results.
import { build } from 'esbuild';
import { chromium } from 'playwright';
import fs from 'fs';
import path from 'path';
import { fileURLToPath, pathToFileURL } from 'url';

const here = path.dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const testName = argv.find(a => !a.startsWith('--') && !a.includes('=') && argv[argv.indexOf(a) - 1] !== '--engine');
if (!testName) { console.error('usage: npm run experiment -- <name> [--engine webgl|webgpu] [NAME=value ...]'); process.exit(1); }
const engine = argv.includes('--engine') ? argv[argv.indexOf('--engine') + 1] : 'webgl';
const ARGS = Object.fromEntries(argv.filter(a => a.includes('=')).map(a => {
  const [k, v] = a.split('='); return [k, isNaN(+v) ? v : +v];
}));

// the solvers as one script that defines window.LiquidSim
const bundle = path.join(here, 'out', 'engine.js');
await build({
  entryPoints: [path.join(here, '..', 'src', 'sim', 'index.ts')],
  bundle: true, format: 'iife', globalName: 'LiquidSim', outfile: bundle, logLevel: 'warning',
});

const browser = await chromium.launch({
  ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }),
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--use-angle=swiftshader',
         '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader'],
});
const page = await browser.newPage();
page.on('console', m => { if (!/GL Driver|performance warning/.test(m.text())) console.log(m.text()); });
page.on('pageerror', e => console.log('page error:', e.message));
await page.goto(pathToFileURL(path.join(here, 'out') + '/').href);   // any file:// origin will do
await page.setContent('<canvas id="c"></canvas>');
await page.addScriptTag({ content: fs.readFileSync(bundle, 'utf8') });

const testFile = path.join(here, testName.endsWith('.js') ? testName : testName + '.js');
const result = await page.evaluate(`(async () => {
  const ARGS = ${JSON.stringify(ARGS)};
  const engine = ${JSON.stringify(engine)};
  const make = opts => engine === 'webgpu'
    ? LiquidSim.WebGPUSim.create(opts)
    : new LiquidSim.WebGLSim(document.getElementById('c').getContext('webgl2'), opts);
  const snapshot = async sim => {
    const f = await sim.readField('F'), c = document.createElement('canvas');
    c.width = f.w; c.height = f.h;
    const ctx = c.getContext('2d'), im = ctx.createImageData(f.w, f.h);
    for (let j = 0; j < f.h; j++) for (let i = 0; i < f.w; i++) {
      const v = Math.min(1, Math.max(0, f.data[j * f.w + i])), q = 4 * ((f.h - 1 - j) * f.w + i);
      im.data[q] = 225 * (1 - v) + 10 * v; im.data[q + 1] = 225 * (1 - v) + 70 * v; im.data[q + 2] = 230 * (1 - v) + 200 * v; im.data[q + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    return c.toDataURL('image/png');
  };
  ${fs.readFileSync(testFile, 'utf8')}
})()`).catch(e => ({ error: e.message }));

for (const [name, url] of Object.entries(result.images || {})) {
  fs.writeFileSync(path.join(here, 'out', name + '.png'), Buffer.from(url.split(',')[1], 'base64'));
}
delete result.images;
console.log(JSON.stringify(result, null, 1));
await browser.close();
