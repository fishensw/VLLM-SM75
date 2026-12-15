import fs from 'node:fs';
import path from 'node:path';
import {resolveManagedSelection} from './plugins/sm75-workbench/lib/managed-model.js';

const marker = '/* sm75-managed-model-selection */';

function replaceOnce(source, anchor, replacement) {
  if (source.split(anchor).length !== 2) {
    throw Error('Harness model selection anchor changed: ' + anchor.slice(0, 70));
  }
  return source.replace(anchor, replacement);
}

export function patchServerModelSelection(source) {
  if (source.includes(marker)) return source;
  // DSH 0.2.2-rc.5+ uses dynamic getters in agentOptions() and clean defaultSelection parameter.
  if (source.includes('const defaults = this.ctx.agentDefaultModel;')) {
    source = replaceOnce(
      source,
      'const defaults = this.ctx.agentDefaultModel;\n\t\treturn {\n\t\t\tget provider() {\n\t\t\t\treturn defaults.currentSelection().provider;\n\t\t\t},\n\t\t\tget model() {\n\t\t\t\treturn defaults.currentSelection().model;\n\t\t\t},\n\t\t\tget reasoningEffort() {\n\t\t\t\treturn defaults.currentSelection().reasoningEffort;\n\t\t\t}\n\t\t};',
      'const defaults = this.ctx.agentDefaultModel;\n\t\tconst cur = () => managedDefault(defaults.currentSelection());\n\t\treturn {\n\t\t\tget provider() {\n\t\t\t\treturn cur().provider;\n\t\t\t},\n\t\t\tget model() {\n\t\t\t\treturn cur().model;\n\t\t\t},\n\t\t\tget reasoningEffort() {\n\t\t\t\treturn cur().reasoningEffort;\n\t\t\t}\n\t\t};',
    );
    source = replaceOnce(
      source,
      'defaultSelection = ctx.agentDefaultModel.currentSelection()',
      'defaultSelection = managedDefault(ctx.agentDefaultModel.currentSelection())',
    );
    const childAnchor = 'const { provider, model } = this.ctx.agentDefaultModel.currentSelection();';
    if (source.includes(childAnchor)) {
      source = source.replaceAll(
        childAnchor,
        'const { provider, model } = managedDefault(this.ctx.agentDefaultModel.currentSelection());',
      );
    }
    return marker + '\nimport {managedDefault,resolveManagedSelection} from "sm75-workbench/managed-model";\n' + source;
  }
  // Legacy 0.2.0-rc.2 fallback
  source = replaceOnce(source, 'if (picked !== void 0) return picked;', 'if (picked !== void 0) return resolveManagedSelection(picked);');
  source = replaceOnce(source, 'if (loggedHeader === void 0) return defaultModel.currentSelection();', 'if (loggedHeader === void 0) return managedDefault(defaultModel.currentSelection());');
  source = replaceOnce(source, 'const logged = loggedHeader.config;\n\t\t\t\treturn {', 'const logged = loggedHeader.config;\n\t\t\t\treturn resolveManagedSelection({');
  source = replaceOnce(source, 'reasoningEffort: logged.reasoningEffort }\n\t\t\t\t};', 'reasoningEffort: logged.reasoningEffort }\n\t\t\t\t});');
  source = replaceOnce(
    source,
    'if (picked?.provider !== provider || picked.model !== model || picked.reasoningEffort !== reasoningEffort) return false;',
    'const effective = resolveManagedSelection(picked);\n                if (effective?.provider !== provider || effective?.model !== model || effective?.reasoningEffort !== reasoningEffort) return false;',
  );
  source = replaceOnce(
    source,
    'agentOptions() {\n\t\tconst { provider, model } = this.ctx.agentDefaultModel.currentSelection();',
    'agentOptions() {\n\t\tconst { provider, model } = managedDefault(this.ctx.agentDefaultModel.currentSelection());',
  );
  source = replaceOnce(
    source,
    'defaultSelection = ctx.agentDefaultModel.currentSelection()',
    'defaultSelection = managedDefault(ctx.agentDefaultModel.currentSelection())',
  );
  return marker + '\nimport {managedDefault,resolveManagedSelection} from "sm75-workbench/managed-model";\n' + source;
}

export function patchClientModelSelection(source) {
  if (source.includes(marker)) return source;
  const replacement = marker + `
const local = catalog.value.groups.find(group=>group.id === 'sm75-local')?.models[0];
const selection = (${resolveManagedSelection.toString()})(projected.next ?? (local ? {provider:'sm75-local',model:local.id} : catalog.value.default),
  local ? {provider:'sm75-local',model:local.id} : null);`;
  for (const anchor of [
    'const selection=projected.next??catalog.value.default;',
    'const selection = projected.next ?? catalog.value.default;',
  ]) {
    if (source.split(anchor).length === 2) {
      return source.replace(anchor, replacement);
    }
  }
  throw Error('Harness model selection client anchor changed');
}

export function applyManagedModelSelection(base) {
  for (const [pkg, patch, file] of [
    ['dsh-api-session-controller', patchServerModelSelection, 'index.js'],
    ['dsh-client-ui-model-selection', patchClientModelSelection, 'client.js'],
  ]) {
    const target = path.join(base, '@deepseek-ai', pkg, 'lib', file);
    fs.writeFileSync(target, patch(fs.readFileSync(target, 'utf8')));
  }
}
