import {applyWorkspaceSearch} from './native-workspace.mjs';
import fs from "node:fs";
import path from "node:path";

export function patchNativeAppearanceRestore(source) {
  const marker = "/* sm75-appearance-restore */";
  if (source.includes(marker)) return source;
  // DSH 0.2.2-rc.5+ uses bootstrapPreference() + pendingWrites + 3-role fontSizes natively.
  if (source.includes("this.preference=bootstrapPreference()") || source.includes("this.preference = bootstrapPreference()")) {
    return source.replace(
      /this\.preference\s*=\s*bootstrapPreference\(\);/,
      marker + `
        const cached = globalThis.__SM75_APPEARANCE_SNAPSHOT__;
        this.preference = cached?.colorMode === "light" || cached?.colorMode === "dark"
          ? cached.colorMode : bootstrapPreference();`,
    );
  }
  const initialize = /(constructor\(ctx, host\) \{[\s\S]*?)this\.preference = DEFAULT_PREFERENCE;/;
  const adopt = /(const section = this\.host\.getSnapshot\(\)\.value;\s*if \(section === void 0\) return;)/;
  const unchanged = /if\s*\(this\.preference === section\.preference && this\.fontSize === fontSize\)\s*return;/;
  for (const pattern of [initialize, adopt, unchanged])
    if ([...source.matchAll(new RegExp(pattern.source, "g"))].length !== 1)
      throw Error("Harness appearance restore anchor changed");
  return source.replace(initialize, (_match, prefix) => prefix + marker + `
        this.sm75AppearanceRestored = false;
        const cached = globalThis.__SM75_APPEARANCE_SNAPSHOT__;
        this.preference = cached?.colorMode === "light" || cached?.colorMode === "dark"
          ? cached.colorMode : DEFAULT_PREFERENCE;
        if (Number.isInteger(cached?.fontSize) && cached.fontSize >= 12 && cached.fontSize <= 17)
          this.fontSize = cached.fontSize;`)
    .replace(adopt, "$1\n        const firstAppearance = this.sm75AppearanceRestored !== true;\n        this.sm75AppearanceRestored = true;")
    .replace(unchanged, "if (!firstAppearance && this.preference === section.preference && this.fontSize === fontSize) return;");
}

export function patchNativeAppearanceWrites(source) {
  // DSH 0.2.2-rc.5+ already implements pendingWrites serialization natively.
  if (source.includes("this.pendingWrites>0") || source.includes("this.pendingWrites > 0")) {
    return source;
  }
  const marker = "/* sm75-appearance-write-settlement */";
  if (source.includes(marker)) return source;
  const themeWrite = "if (isThemePreference(id)) this.host.set(THEME_PREFERENCE_FIELD, id);";
  const fontWrite = /\/\* sm75-font-write-settlement \*\/[\s\S]*?this\.sm75FontWrite = Promise\.resolve\(this\.host\.set\(FONT_SIZE_FIELD, px\)\)\.then\([\s\S]*?\n        \);/;
  const fontAdopt = "const fontSize = this.sm75FontPending ? this.fontSize : section.fontSize;";
  const preferenceCheck = "this.preference === section.preference && this.fontSize === fontSize";
  const preferenceAdopt = "this.preference = section.preference;";
  const adoptMethod = "adopt() {";
  for (const anchor of [themeWrite, fontAdopt, preferenceCheck, preferenceAdopt, adoptMethod])
    if (source.split(anchor).length !== 2) throw Error("Harness appearance write anchor changed");
  if ([...source.matchAll(new RegExp(fontWrite.source, "g"))].length !== 1)
    throw Error("Harness font write settlement anchor changed");
  source = source.replace(themeWrite, "if (isThemePreference(id)) this.sm75QueueAppearanceWrite(THEME_PREFERENCE_FIELD, id);")
    .replace(fontWrite, "/* sm75-font-write-settlement */\n        this.sm75FontWrite = this.sm75QueueAppearanceWrite(FONT_SIZE_FIELD, px);")
    .replace(fontAdopt, "const fontSize = this.sm75AppearancePending ? this.fontSize : Math.max(12, Math.min(17, section.fontSize));\n        const preference = this.sm75AppearancePending ? this.preference : section.preference;")
    .replace(preferenceCheck, "this.preference === preference && this.fontSize === fontSize")
    .replace(preferenceAdopt, "this.preference = preference;")
    .replace(adoptMethod, marker + `
      sm75QueueAppearanceWrite(field, value) {
        const generation = this.sm75AppearanceGeneration = (this.sm75AppearanceGeneration || 0) + 1;
        this.sm75AppearancePending = true;
        if (field === FONT_SIZE_FIELD) this.sm75FontPending = true;
        const finish = () => {
          if (generation !== this.sm75AppearanceGeneration) return;
          this.sm75AppearancePending = false;
          this.sm75FontPending = false;
          this.adopt();
        };
        this.sm75AppearanceWrite = Promise.resolve(this.host.set(field, value)).then(
          accepted => { finish(); return accepted; },
          error => { finish(); this.ctx.logger?.warn?.("Unable to save appearance settings", error); return false; }
        );
        return this.sm75AppearanceWrite;
      }
      adopt() {`);
  return source;
}

export function applyUnifiedShell(base) {
  applyWorkspaceSearch(base);
  for (const [pkg, name, renderer] of [
    ["dsh-client-ui-layout", "AppFrame", "frame"],
    ["dsh-client-ui-sidebar", "SidebarRoot", "sidebar"],
    ["dsh-client-ui-conversation", "ConversationHeader", "header"],
    ["dsh-client-ui-settings-general", "SettingsRoot", "settings"],
    ["dsh-client-ui-settings-general", "GeneralSection", "generalSettings"],
  ]) {
    const file = path.join(base, "@deepseek-ai", pkg, "lib/client.js");
    let source = fs.readFileSync(file, "utf8");
    const marker = "/* sm75-unified-shell:" + name + " */";
    if (source.includes(marker)) continue;
    const anchor = "function " + name + "(";
    if (source.split(anchor).length !== 2) throw Error("Harness unified shell anchor changed: " + name);
    source = source.replace(anchor, marker + "\nfunction " + name + "(props) {\n"
      + "  const shell = globalThis.__SM75_NATIVE_SHELL__;\n"
      + "  if (!shell) throw Error('SM75 unified shell is not ready');\n"
      + "  return shell." + renderer + "(props, Native" + name + ");\n}\nfunction Native" + name + "(");
    fs.writeFileSync(file, source);
  }

  const layoutFile = path.join(base, "@deepseek-ai/dsh-client-ui-layout", "lib/client.js");
  let layoutSource = fs.readFileSync(layoutFile, "utf8");
  const titleMarker = "/* sm75-native-document-title */";
  if (!layoutSource.includes(titleMarker)) {
    const delegate = "return shell.frame(props, NativeAppFrame);";
    if (layoutSource.split(delegate).length !== 2 || layoutSource.split("function DocumentTitle(").length !== 2)
      throw Error("Harness native document title anchor changed");
    layoutSource = layoutSource.replace(delegate, titleMarker + "\n  return shell.frame({...props, sm75DocumentTitle: DocumentTitle}, NativeAppFrame);");
    fs.writeFileSync(layoutFile, layoutSource);
  }

  const themeFile = path.join(base, "@deepseek-ai/dsh-client-ui-theme", "lib/client.js");
  let theme = fs.readFileSync(themeFile, "utf8");
  theme = patchNativeAppearanceWrites(patchNativeAppearanceRestore(theme));
  fs.writeFileSync(themeFile, theme);

  // Prefix /open-in-app/ routes under /harness-ui/open-in-app/ (supports both quoted & template-literal minified bundles)
  const openInAppFile = path.join(base, "@deepseek-ai/dsh-client-ui-open-in-app", "lib/client.js");
  let openSource = fs.readFileSync(openInAppFile, "utf8");
  if (!openSource.includes("/harness-ui/open-in-app/")) {
    let replaced = false;
    for (const [from, to] of [
      ['"/open-in-app/', '"/harness-ui/open-in-app/'],
      ['`/open-in-app/', '`/harness-ui/open-in-app/'],
    ]) {
      if (openSource.includes(from)) {
        openSource = openSource.replaceAll(from, to);
        replaced = true;
      }
    }
    if (!replaced) throw Error("Harness open-in-app route anchor changed");
    fs.writeFileSync(openInAppFile, openSource);
  }

  /* sm75-dsh-file-preview-and-download */
  const applyAnyPatch = (relPath, marker, candidates) => {
    const targetFile = path.join(base, relPath);
    if (!fs.existsSync(targetFile)) return;
    const text = fs.readFileSync(targetFile, "utf8");
    if (text.includes(marker)) return;
    for (const [anchor, replacement] of candidates) {
      if (text.split(anchor).length === 2) {
        fs.writeFileSync(targetFile, text.replace(anchor, replacement));
        return;
      }
    }
    throw Error(`SM75 DSH patch anchor missed in ${relPath} (${marker})`);
  };

  applyAnyPatch(
    "@deepseek-ai/dsh-client-resources/lib/client.js",
    "/* sm75-non-special-url-compat */",
    [
      [
        'function protocolOf(address){let parsed;',
        'function protocolOf(address){/* sm75-non-special-url-compat */if(typeof address==="string"){const m=/^dsh-resource:\\/\\/([^/?#]+)/i.exec(address);if(m!==null)return m[1].toLowerCase();}let parsed;',
      ],
      [
        'function protocolOf(address) {\n\t\t\tlet parsed;',
        'function protocolOf(address) {\n\t\t\t/* sm75-non-special-url-compat */\n\t\t\tif (typeof address === "string") {\n\t\t\t\tconst match = /^dsh-resource:\\/\\/([^/?#]+)/i.exec(address);\n\t\t\t\tif (match !== null) return match[1].toLowerCase();\n\t\t\t}\n\t\t\tlet parsed;',
      ],
    ],
  );

  applyAnyPatch(
    "@deepseek-ai/dsh-client-ui-sidebar-right/lib/client.js",
    "/* sm75-non-special-url-compat */",
    [
      [
        'function pathOf(address){try{return new URL(address).pathname}',
        'function pathOf(address){/* sm75-non-special-url-compat */if(typeof address==="string"){const m=/^dsh-resource:\\/\\/[^/?#]+(\\/[^?#]*)/i.exec(address);if(m!==null)return m[1];if(/^dsh-resource:\\/\\/[^/?#]+(?:[?#]|$)/i.test(address))return"";}try{return new URL(address).pathname}',
      ],
      [
        'function pathOf(address) {\n\t\t\ttry {\n\t\t\t\treturn new URL(address).pathname;',
        'function pathOf(address) {\n\t\t\t/* sm75-non-special-url-compat */\n\t\t\tif (typeof address === "string") {\n\t\t\t\tconst match = /^dsh-resource:\\/\\/[^/?#]+(\\/[^?#]*)/i.exec(address);\n\t\t\t\tif (match !== null) return match[1];\n\t\t\t\tif (/^dsh-resource:\\/\\/[^/?#]+(?:[?#]|$)/i.test(address)) return "";\n\t\t\t}\n\t\t\ttry {\n\t\t\t\treturn new URL(address).pathname;',
      ],
    ],
  );

  applyAnyPatch(
    "@deepseek-ai/dsh-client-ui-subagent/lib/client.js",
    "/* sm75-non-special-url-compat */",
    [
      [
        'if(url.protocol!==`dsh-resource:`||url.hostname.toLowerCase()!==`subagentchat`)return void 0;const parts=url.pathname.split(`/`).filter(Boolean);',
        '/* sm75-non-special-url-compat */const _m=typeof value==="string"?/^dsh-resource:\\/\\/([^/?#]+)(\\/[^?#]*)/i.exec(value):null;const _h=_m!==null?_m[1].toLowerCase():url.hostname.toLowerCase();const _p=_m!==null?_m[2]:url.pathname;if(url.protocol!==`dsh-resource:`||_h!==`subagentchat`)return void 0;const parts=_p.split(`/`).filter(Boolean);',
      ],
      [
        'if (url.protocol !== "dsh-resource:" || url.hostname.toLowerCase() !== "subagentchat") return void 0;\n\t\t\tconst parts = url.pathname.split("/").filter(Boolean);',
        '/* sm75-non-special-url-compat */\n\t\t\tconst rawMatch = typeof value === "string" ? /^dsh-resource:\\/\\/([^/?#]+)(\\/[^?#]*)/i.exec(value) : null;\n\t\t\tconst host = rawMatch !== null ? rawMatch[1].toLowerCase() : url.hostname.toLowerCase();\n\t\t\tconst rawPath = rawMatch !== null ? rawMatch[2] : url.pathname;\n\t\t\tif (url.protocol !== "dsh-resource:" || host !== "subagentchat") return void 0;\n\t\t\tconst parts = rawPath.split("/").filter(Boolean);',
      ],
    ],
  );

  applyAnyPatch(
    "@deepseek-ai/dsh-client-ui-sidebar-documentpreview/lib/client.js",
    "/* sm75-html-interactive-preview */",
    [
      [
        'hooks:{interactivePreview:ctx.configForms.developerTools.enabled},',
        '/* sm75-html-interactive-preview */hooks:{interactivePreview:{getSnapshot:()=>true,subscribe:()=>()=>{}}},',
      ],
      [
        'hooks: { interactivePreview: ctx.configForms.developerTools.enabled },',
        '/* sm75-html-interactive-preview */\n\t\t\t\t\thooks: { interactivePreview: { getSnapshot: () => true, subscribe: () => () => {} } },',
      ],
    ],
  );

  applyAnyPatch(
    "@deepseek-ai/dsh-client-ui-deliverables/lib/client.js",
    "/* sm75-deliverable-download-path */",
    [
      [
        'actions:renderSlot(`deliverables.file.actions`,{actionUrl:presentedFileUrl(sessionId,file.seq,file.index),',
        'actions:renderSlot(`deliverables.file.actions`,{/* sm75-deliverable-download-path */absolutePath:resolveWorkspacePath(cwd,file.path),actionUrl:presentedFileUrl(sessionId,file.seq,file.index),',
      ],
      [
        'actions: renderSlot("deliverables.file.actions", {\n\t\t\t\t\t\t\t\tactionUrl: presentedFileUrl(sessionId, file.seq, file.index),',
        'actions: renderSlot("deliverables.file.actions", {\n\t\t\t\t\t\t\t\t/* sm75-deliverable-download-path */\n\t\t\t\t\t\t\t\tabsolutePath: resolveWorkspacePath(cwd, file.path),\n\t\t\t\t\t\t\t\tactionUrl: presentedFileUrl(sessionId, file.seq, file.index),',
      ],
    ],
  );
}
