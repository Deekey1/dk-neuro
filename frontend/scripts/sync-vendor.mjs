import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const nm = path.join(root, 'node_modules');
const pubVendor = path.join(root, 'public', 'vendor');

// 1) Offline Three.js for browser coding sandbox iframe
const threeDst = path.join(pubVendor, 'three');
const addonsDst = path.join(threeDst, 'addons');
fs.mkdirSync(addonsDst, { recursive: true });
const threeSrc = path.join(nm, 'three', 'build', 'three.module.min.js');
if (fs.existsSync(threeSrc)) {
  fs.copyFileSync(threeSrc, path.join(threeDst, 'three.module.js'));
}
const addonDirs = ['controls', 'geometries', 'environments', 'postprocessing', 'shaders', 'utils', 'renderers', 'objects'];
for (const dir of addonDirs) {
  const srcDir = path.join(nm, 'three', 'examples', 'jsm', dir);
  if (fs.existsSync(srcDir)) {
    fs.cpSync(srcDir, path.join(addonsDst, dir), { recursive: true });
  }
}

// 2) Self-hosted wllama v4 WASM runtime (llama.cpp WebAssembly)
const wllamaSrc = path.join(nm, '@wllama', 'wllama', 'esm', 'wasm', 'wllama.wasm');
const wllamaDst = path.join(pubVendor, 'wllama');
fs.mkdirSync(wllamaDst, { recursive: true });
if (fs.existsSync(wllamaSrc)) {
  fs.copyFileSync(wllamaSrc, path.join(wllamaDst, 'wllama.wasm'));
}
console.log('[sync-vendor] synced Three.js + wllama.wasm into public/vendor/');
