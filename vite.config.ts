import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';
import { viteSingleFile } from 'vite-plugin-singlefile';

// `npm run build` writes one self-contained dist/index.html (scripts and styles inlined),
// so the page can be opened straight from disk or shared as a single file.
export default defineConfig({
  plugins: [vue(), viteSingleFile()],
  base: './',
  build: { target: 'es2022' },
});
