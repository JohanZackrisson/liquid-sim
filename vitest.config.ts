import { defineConfig } from 'vitest/config';
import { playwright } from '@vitest/browser-playwright';

// Two test projects:
//   unit: the engine-independent physics helpers, in Node (fast)
//   gpu:  both solvers, in headless Chrome with WebGL2 and WebGPU
// The GPU tests use the installed Google Chrome (set CHROME to use another executable). They run
// on SwiftShader, Chrome's CPU implementation of WebGL2 and WebGPU, so they behave the same on
// every machine; set HARDWARE_GPU=1 to use the real graphics card instead.
const chrome = process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' };
const swiftShader = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--enable-features=Vulkan',
                     '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader'];

export default defineConfig({
  test: {
    projects: [
      {
        test: {
          name: 'unit',
          include: ['tests/unit/**/*.test.ts'],
          environment: 'node',
        },
      },
      {
        test: {
          name: 'gpu',
          include: ['tests/gpu/**/*.test.ts'],
          testTimeout: 180_000,
          fileParallelism: false,   // one simulation at a time keeps timings and memory predictable
          browser: {
            enabled: true,
            headless: true,
            screenshotFailures: false,
            provider: playwright({
              launchOptions: {
                ...chrome,
                args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', ...(process.env.HARDWARE_GPU ? [] : swiftShader)],
              },
            }),
            instances: [{ browser: 'chromium' }],
          },
        },
      },
    ],
  },
});
