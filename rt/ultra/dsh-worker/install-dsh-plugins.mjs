#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Clean, zero-monkey-patch plugin installer for @deepseek-ai/dsh@0.4.0-rc.2.
// Installs custom SM75 plugins into DSH node_modules without SHA-256 bundle patching.

import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const TARGET_DSH_VERSION = process.env.DSH_VERSION || '0.4.0-rc.2';
const CUSTOM_PLUGINS = Object.freeze([
  'sm75-workbench',
  'sm75-brand',
  'dsh-watcher',
  'sm75-workspace-tools',
]);
const RETIRED_PACKAGES = Object.freeze([
  '@deepseek-ai/dsh-client-ui-token-usage',
  '@deepseek-ai/dsh-agent-tool-presentation',
  '@deepseek-ai/dsh-experimental-ralph-bundle',
  '@deepseek-ai/dsh-tool-workflow',
  '@deepseek-ai/dsh-workflow-ptc',
]);

function copyDirectory(src, dst) {
  fs.mkdirSync(dst, {recursive: true});
  for (const entry of fs.readdirSync(src, {withFileTypes: true})) {
    const from = path.join(src, entry.name);
    const to = path.join(dst, entry.name);
    if (entry.isDirectory()) {
      copyDirectory(from, to);
    } else if (entry.isFile()) {
      fs.copyFileSync(from, to);
    } else {
      throw new Error(`Unexpected non-regular plugin entry: ${from}`);
    }
  }
}

export function installDshPlugins(
  base = '/opt/harness/node_modules',
  pluginsDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../workbench/console/plugins'),
) {
  const manifestPath = path.join(base, '@deepseek-ai', 'dsh', 'package.json');
  if (!fs.existsSync(manifestPath)) {
    throw new Error(`Missing DSH manifest at ${manifestPath}`);
  }
  const app = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  if (app.version !== TARGET_DSH_VERSION) {
    throw new Error(`Expected @deepseek-ai/dsh@${TARGET_DSH_VERSION}, found ${app.version ?? 'unknown'}`);
  }
  app.dependencies ||= {};
  for (const retired of RETIRED_PACKAGES) {
    delete app.dependencies[retired];
  }
  // Remove obsolete token-usage bundle if copied from an older asset layer.
  fs.rmSync(path.join(base, '@deepseek-ai', 'dsh-client-ui-token-usage'), {recursive: true, force: true});

  const installed = [];
  for (const name of CUSTOM_PLUGINS) {
    const source = path.join(pluginsDir, name);
    if (!fs.existsSync(path.join(source, 'package.json'))) {
      throw new Error(`Missing plugin package.json for ${name} at ${source}`);
    }
    const target = path.join(base, name);
    fs.rmSync(target, {recursive: true, force: true});
    copyDirectory(source, target);
    const pkg = JSON.parse(fs.readFileSync(path.join(target, 'package.json'), 'utf8'));
    if (pkg.name !== name) {
      throw new Error(`Plugin package name mismatch: expected ${name}, got ${pkg.name}`);
    }
    app.dependencies[name] = pkg.version;
    installed.push(`${name}@${pkg.version}`);
  }
  fs.writeFileSync(manifestPath, `${JSON.stringify(app, null, 2)}\n`, 'utf8');
  return {dshVersion: app.version, installed};
}

function isMainModule() {
  if (!process.argv[1]) return false;
  try {
    return fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url);
  } catch {
    return path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
  }
}

if (isMainModule()) {
  const result = installDshPlugins(process.argv[2], process.argv[3]);
  console.log(JSON.stringify(result));
}
