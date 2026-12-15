import fs from 'node:fs';
import path from 'node:path';

// Harness 0.2.2-rc.5+ natively restricts dsh-hmr watches to target.filename via
// `ignored: (path) => { const remainder = relative(resolve(path), target.filename); ... }`.
// Keep this entrypoint as a verified no-op on 0.2.2+ while retaining the legacy
// guard if run against 0.2.0-rc.2.
export function applyNativeConfigWatch(base) {
  const root = path.join(base, '@deepseek-ai/dsh-hmr');
  const file = path.join(root, 'lib/index.js');
  const source = fs.readFileSync(file, 'utf8');
  if (source.includes('relative(resolve(path), target.filename)') || source.includes('/* sm75-exact-config-watch */')) {
    return;
  }
  const anchor = 'const watcher = watch(target.root, {';
  if (source.split(anchor).length !== 2) throw Error('Harness config watcher anchor changed');
  let patched = source.replace(anchor, `/* sm75-exact-config-watch */
  const configWatchPaths = new Set();
  for (let current of [resolve(filename), target.filename]) {
    while (!configWatchPaths.has(current)) {
      configWatchPaths.add(current);
      const parent = dirname(current);
      if (parent === current) break;
      current = parent;
    }
  }
  const watcher = watch(target.root, {`);
  const options = '...watchOptions,\n\t\tdepth: target.depth,';
  if (patched.split(options).length !== 2) throw Error('Harness config watcher options changed');
  patched = patched.replace(options, '...watchOptions,\n\t\tignored: observed => !configWatchPaths.has(resolve(observed)),\n\t\tdepth: target.depth,');
  fs.writeFileSync(file, patched);
}
