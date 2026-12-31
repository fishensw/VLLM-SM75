import React, { useMemo, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import '../styles/chat-bench-b8.css';

/**
 * LAN HTTP-safe clipboard copy helper.
 * Uses navigator.clipboard when in a secure context, with offscreen textarea +
 * document.execCommand('copy') fallback for plain HTTP LAN access.
 */
export async function copyTextSafe(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard && typeof window !== 'undefined' && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // fall through to execCommand fallback
    }
  }
  if (typeof document === 'undefined') return false;
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', 'true');
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    ta.style.top = '0';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    ta.setSelectionRange(0, text.length);
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function sanitizeSafeUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith('#') || (trimmed.startsWith('/') && !trimmed.startsWith('//'))) {
    return trimmed;
  }
  try {
    const parsed = new URL(trimmed);
    const proto = parsed.protocol.toLowerCase();
    if (proto === 'http:' || proto === 'https:' || proto === 'mailto:') {
      return parsed.href;
    }
  } catch {
    return null;
  }
  return null;
}

type TokenKind = 'plain' | 'comment' | 'string' | 'number' | 'keyword' | 'key' | 'type';

interface CodeToken {
  kind: TokenKind;
  text: string;
}

const LANG_KEYWORDS: Record<string, Set<string>> = {
  js: new Set([
    'async', 'await', 'break', 'case', 'catch', 'class', 'const', 'continue', 'default',
    'delete', 'else', 'export', 'extends', 'false', 'finally', 'for', 'from', 'function',
    'if', 'import', 'in', 'instanceof', 'interface', 'let', 'new', 'null', 'of', 'return',
    'switch', 'this', 'throw', 'true', 'try', 'type', 'typeof', 'undefined', 'var', 'void', 'while',
  ]),
  rust: new Set([
    'as', 'async', 'await', 'break', 'const', 'continue', 'crate', 'dyn', 'else', 'enum',
    'extern', 'false', 'fn', 'for', 'if', 'impl', 'in', 'let', 'loop', 'match', 'mod', 'move',
    'mut', 'pub', 'ref', 'return', 'self', 'Self', 'static', 'struct', 'super', 'trait',
    'true', 'type', 'unsafe', 'use', 'where', 'while', 'Some', 'None', 'Ok', 'Err',
  ]),
  python: new Set([
    'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def', 'del',
    'elif', 'else', 'except', 'False', 'finally', 'for', 'from', 'global', 'if', 'import',
    'in', 'is', 'lambda', 'None', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return',
    'True', 'try', 'while', 'with', 'yield',
  ]),
  sql: new Set([
    'select', 'from', 'where', 'join', 'inner', 'left', 'right', 'full', 'outer', 'cross',
    'on', 'group', 'by', 'having', 'order', 'asc', 'desc', 'limit', 'offset', 'union', 'all',
    'as', 'and', 'or', 'not', 'null', 'is', 'in', 'exists', 'between', 'like', 'case', 'when',
    'then', 'else', 'end', 'with', 'distinct', 'insert', 'into', 'values', 'update', 'set',
    'delete', 'create', 'table', 'view', 'drop', 'alter', 'count', 'sum', 'avg', 'min', 'max',
    'cast', 'coalesce', 'over', 'partition', 'true', 'false',
  ]),
  bash: new Set([
    'if', 'then', 'elif', 'else', 'fi', 'for', 'while', 'do', 'done', 'case', 'esac', 'in',
    'function', 'export', 'local', 'readonly', 'return', 'exit', 'echo', 'printf', 'set',
    'unset', 'source', 'true', 'false', 'sudo', 'docker', 'curl', 'python3', 'node', 'cargo',
  ]),
  json: new Set(['true', 'false', 'null']),
  yaml: new Set(['true', 'false', 'null', 'yes', 'no']),
};

function normalizeLang(lang: string): string {
  const low = lang.trim().toLowerCase();
  if (low === 'ts' || low === 'tsx' || low === 'jsx' || low === 'javascript' || low === 'typescript' || low === 'mjs' || low === 'cjs') {
    return 'js';
  }
  if (low === 'rs' || low === 'rust') return 'rust';
  if (low === 'py' || low === 'python') return 'python';
  if (low === 'sql' || low === 'duckdb' || low === 'postgres') return 'sql';
  if (low === 'sh' || low === 'bash' || low === 'shell' || low === 'zsh' || low === 'console') return 'bash';
  if (low === 'json' || low === 'jsonc') return 'json';
  if (low === 'yml' || low === 'yaml' || low === 'toml') return 'yaml';
  return low;
}

function tokenizeLine(line: string, lang: string): CodeToken[] {
  const norm = normalizeLang(lang);
  const kw = LANG_KEYWORDS[norm];
  const tokens: CodeToken[] = [];
  const push = (kind: TokenKind, text: string) => {
    if (!text) return;
    const last = tokens[tokens.length - 1];
    if (last && last.kind === kind) {
      last.text += text;
    } else {
      tokens.push({ kind, text });
    }
  };

  let i = 0;
  const n = line.length;

  while (i < n) {
    const ch = line[i];
    const next = i + 1 < n ? line[i + 1] : '';

    // Line comments
    if ((norm === 'js' || norm === 'rust' || norm === 'c' || norm === 'cpp' || norm === 'go' || norm === 'cuda') && ch === '/' && next === '/') {
      push('comment', line.slice(i));
      break;
    }
    if ((norm === 'python' || norm === 'bash' || norm === 'yaml') && ch === '#') {
      push('comment', line.slice(i));
      break;
    }
    if (norm === 'sql' && ch === '-' && next === '-') {
      push('comment', line.slice(i));
      break;
    }

    // Strings
    if (ch === '"' || ch === "'" || (norm === 'js' && ch === '`')) {
      const quote = ch;
      let j = i + 1;
      while (j < n) {
        if (line[j] === '\\' && j + 1 < n) {
          j += 2;
          continue;
        }
        if (line[j] === quote) {
          j += 1;
          break;
        }
        j += 1;
      }
      const lit = line.slice(i, j);
      if (norm === 'json' && quote === '"') {
        let k = j;
        while (k < n && line[k] === ' ') k++;
        push(line[k] === ':' ? 'key' : 'string', lit);
      } else {
        push('string', lit);
      }
      i = j;
      continue;
    }

    // Bash flags and variables
    if (norm === 'bash' && ch === '$' && i + 1 < n && /[A-Za-z_{]/.test(line[i + 1])) {
      let j = i + 1;
      if (line[j] === '{') {
        while (j < n && line[j] !== '}') j++;
        if (j < n) j++;
      } else {
        while (j < n && /[A-Za-z0-9_]/.test(line[j])) j++;
      }
      push('key', line.slice(i, j));
      i = j;
      continue;
    }
    if (norm === 'bash' && ch === '-' && next === '-' && i > 0 && /\s/.test(line[i - 1])) {
      let j = i + 2;
      while (j < n && /[A-Za-z0-9_-]/.test(line[j])) j++;
      push('type', line.slice(i, j));
      i = j;
      continue;
    }

    // Numbers
    if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_]/.test(line[i - 1]))) {
      let j = i + 1;
      while (j < n && /[0-9a-fA-FxXoObB_.]/.test(line[j])) j++;
      push('number', line.slice(i, j));
      i = j;
      continue;
    }

    // Identifiers / keywords / YAML keys
    if (/[A-Za-z_]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_-]/.test(line[j]) && (norm === 'yaml' || line[j] !== '-')) j++;
      const word = line.slice(i, j);
      if (norm === 'yaml' && line[j] === ':') {
        push('key', word);
      } else if (kw && (kw.has(word) || (norm === 'sql' && kw.has(word.toLowerCase())))) {
        push('keyword', word);
      } else if (norm === 'rust' && /^[A-Z][A-Za-z0-9_]*$/.test(word)) {
        push('type', word);
      } else {
        push('plain', word);
      }
      i = j;
      continue;
    }

    push('plain', ch);
    i += 1;
  }

  return tokens;
}

function tokenStyle(kind: TokenKind): React.CSSProperties | undefined {
  switch (kind) {
    case 'comment':
      return { color: 'var(--text-muted)', fontStyle: 'italic' };
    case 'string':
      return { color: 'var(--ok)' };
    case 'number':
      return { color: 'var(--warn)' };
    case 'keyword':
      return { color: 'var(--accent-text)', fontWeight: 550 };
    case 'key':
      return { color: 'var(--info)' };
    case 'type':
      return { color: 'var(--brand-gold)' };
    default:
      return undefined;
  }
}

const CodeBlock: React.FC<{ language: string; code: string }> = ({ language, code }) => {
  const [copied, setCopied] = useState(false);

  const lines = useMemo(() => {
    const trimmed = code.endsWith('\n') ? code.slice(0, -1) : code;
    return trimmed.split('\n');
  }, [code]);

  const handleCopy = async () => {
    const ok = await copyTextSafe(code);
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    }
  };

  return (
    <div
      style={{
        margin: '10px 0',
        border: '1px solid var(--border-strong)',
        borderRadius: 'var(--r-md)',
        overflow: 'hidden',
        background: 'var(--bg-code)',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '6px 12px',
          background: 'var(--bg-sidebar)',
          borderBottom: '1px solid var(--border-hairline)',
          fontSize: 'var(--text-xs)',
          color: 'var(--text-secondary)',
        }}
      >
        <span className="mono">{language || 'text'}</span>
        <button
          type="button"
          className="btn btn-ghost btn-xs"
          style={{ height: 24, padding: '0 8px', gap: 5 }}
          onClick={() => void handleCopy()}
        >
          {copied ? <Check size={12} style={{ color: 'var(--ok)' }} /> : <Copy size={12} />}
          <span>{copied ? '已复制' : '复制'}</span>
        </button>
      </div>
      <pre
        className="mono"
        style={{
          margin: 0,
          padding: '12px 14px',
          overflowX: 'auto',
          fontSize: 'var(--text-sm)',
          lineHeight: 1.55,
          color: 'var(--text-primary)',
          tabSize: 2,
        }}
      >
        <code>
          {lines.map((line, li) => (
            <React.Fragment key={li}>
              {tokenizeLine(line, language).map((tok, ti) => (
                <span key={ti} style={tokenStyle(tok.kind)}>
                  {tok.text}
                </span>
              ))}
              {li < lines.length - 1 ? '\n' : null}
            </React.Fragment>
          ))}
        </code>
      </pre>
    </div>
  );
};

function isAsciiAlnum(ch: string | undefined): boolean {
  return Boolean(ch && /[A-Za-z0-9]/.test(ch));
}

function escapeHtmlFallback(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function renderMathHtml(tex: string, displayMode: boolean): string {
  try {
    return katex.renderToString(tex, {
      displayMode,
      throwOnError: false,
      strict: 'ignore',
      trust: false,
      output: 'htmlAndMathml',
      maxSize: 100,
      maxExpand: 1000,
    });
  } catch {
    return `<span class="katex-error">${escapeHtmlFallback(tex)}</span>`;
  }
}

function isEscaped(str: string, idx: number): boolean {
  let bs = 0;
  let k = idx - 1;
  while (k >= 0 && str[k] === '\\') {
    bs++;
    k--;
  }
  return bs % 2 === 1;
}

const ESCAPABLE_INLINE_PUNCT = new Set(['\\', '$', '*', '_', '|', '[', ']', '~']);

interface InlineMathSpan {
  rawEnd: number;
  tex: string;
  displayMode: boolean;
}

/**
 * Scan a balanced inline math span (`\(...\)`, inline `$$...$$`, or currency-safe `$...$`)
 * starting at `pos`. Shared across `renderInline`, `findClosingInlineDelim`, and `splitTableRow`
 * so emphasis/table boundaries never tear apart LaTeX formulas.
 */
function matchInlineMathSpan(text: string, pos: number): InlineMathSpan | null {
  if (pos < 0 || pos >= text.length || isEscaped(text, pos)) {
    return null;
  }

  // 1. LaTeX inline \(...\)
  if (text[pos] === '\\' && text[pos + 1] === '(') {
    let k = pos + 2;
    while (k < text.length) {
      if (text[k] === '\n' && /^[ \t]*\n/.test(text.slice(k + 1))) {
        return null;
      }
      if (text[k] === ')' && isEscaped(text, k)) {
        const tex = text.slice(pos + 2, k - 1);
        return tex.trim().length > 0 ? { rawEnd: k + 1, tex, displayMode: false } : null;
      }
      k++;
    }
    return null;
  }

  if (text[pos] !== '$') {
    return null;
  }

  // 2. Inline $$...$$
  if (text[pos + 1] === '$') {
    if (text[pos + 2] === '$') return null;
    let k = pos + 2;
    while (k + 1 < text.length) {
      if (text[k] === '\n' && /^[ \t]*\n/.test(text.slice(k + 1))) {
        return null;
      }
      if (text[k] === '`') {
        return null;
      }
      if (text[k] === '$' && text[k + 1] === '$' && !isEscaped(text, k)) {
        const tex = text.slice(pos + 2, k).trim();
        return tex.length > 0 ? { rawEnd: k + 2, tex, displayMode: true } : null;
      }
      k++;
    }
    return null;
  }

  // 3. Single-dollar $...$ with strict currency, shell-var & word-embedded safety:
  // - Opening `$` NOT preceded by ASCII alphanumeric `[A-Za-z0-9]` (`A$B$C`), and NOT followed by whitespace;
  // - Closing `$` NOT preceded by whitespace, `=`, or unescaped `\` (`env $FOO=$BAR`),
  //   and NOT followed by ASCII alphanumeric `[A-Za-z0-9]` (`$100-$200`, `$FOO=$BAR`, `A$B$C`);
  // - CJK characters/punctuation adjacent to `$` (`$100，接受率$\alpha=0.58$`) and `($\alpha$)` remain valid;
  // - First unescaped `$` encountered must validly close (never steal a subsequent formula's `$`).
  if (pos > 0 && isAsciiAlnum(text[pos - 1])) {
    return null;
  }
  const firstAfter = text[pos + 1];
  if (!firstAfter || /\s/.test(firstAfter)) {
    return null;
  }
  if (
    /[0-9]/.test(firstAfter) &&
    /^\$[0-9][0-9,.]*[ \t]*[，。；：、！？）元美]/.test(text.slice(pos))
  ) {
    return null;
  }

  let k = pos + 1;
  while (k < text.length) {
    if (text[k] === '\n' && /^[ \t]*\n/.test(text.slice(k + 1))) {
      return null;
    }
    if (text[k] === '`') {
      return null;
    }
    if (text[k] === '$' && !isEscaped(text, k)) {
      if (text[k + 1] === '$' || k === pos + 1) {
        return null;
      }
      if (/\s/.test(text[k - 1]) || text[k - 1] === '=') {
        return null;
      }
      if (isAsciiAlnum(text[k + 1])) {
        return null;
      }
      const tex = text.slice(pos + 1, k);
      return tex.trim().length > 0 ? { rawEnd: k + 1, tex, displayMode: false } : null;
    }
    k++;
  }
  return null;
}

/**
 * Find the closing index of an inline emphasis/strike delimiter starting search at `from`,
 * skipping over balanced inline backtick spans, balanced math spans, and respecting CommonMark intraword `_` rules.
 */
function findClosingInlineDelim(
  text: string,
  openStart: number,
  delim: '**' | '__' | '~~' | '*' | '_' | '***',
): number {
  const dLen = delim.length;
  const openEnd = openStart + dLen;
  if (openEnd >= text.length) return -1;
  // Opening delimiter must not be immediately followed by whitespace
  if (/\s/.test(text[openEnd])) return -1;
  // CommonMark §6.2: underscore emphasis cannot open inside a word (e.g. snake_case_var)
  if ((delim === '_' || delim === '__') && isAsciiAlnum(text[openStart - 1])) {
    return -1;
  }

  let i = openEnd;
  while (i + dLen <= text.length) {
    // Skip over balanced inline code spans so `a**b` does not prematurely close **...**
    if (text[i] === '`') {
      let runLen = 0;
      while (i + runLen < text.length && text[i + runLen] === '`') runLen++;
      let scan = i + runLen;
      let matched = -1;
      while (scan < text.length) {
        if (text[scan] === '`') {
          let cLen = 0;
          while (scan + cLen < text.length && text[scan + cLen] === '`') cLen++;
          if (cLen === runLen) {
            matched = scan + cLen;
            break;
          }
          scan += cLen;
        } else {
          scan++;
        }
      }
      if (matched !== -1) {
        i = matched;
        continue;
      }
      i += runLen;
      continue;
    }

    // Skip over balanced inline math spans ($...$, $$...$$, \(...\)) so * or _ inside TeX never tears bold/italic
    if (text[i] === '$' || (text[i] === '\\' && text[i + 1] === '(')) {
      const mathSpan = matchInlineMathSpan(text, i);
      if (mathSpan) {
        i = mathSpan.rawEnd;
        continue;
      }
    }

    if (text[i] === '\\' && i + 1 < text.length) {
      i += 2;
      continue;
    }

    if (text.startsWith(delim, i)) {
      const ch = delim[0];
      // For single `*` or `_`, avoid matching half of `**` or `__`
      const singleCollides =
        dLen === 1 && (text[i - 1] === ch || text[i + 1] === ch);
      const prevChar = text[i - 1];
      const nextChar = text[i + dLen];
      const hasContent = i > openEnd;
      const validRightFlank = hasContent && !/\s/.test(prevChar);
      const underscoreOk =
        (delim !== '_' && delim !== '__') || !isAsciiAlnum(nextChar);
      if (!singleCollides && validRightFlank && underscoreOk) {
        return i;
      }
    }
    i++;
  }
  return -1;
}

function renderInline(text: string, keyPrefix: string, depth = 0): React.ReactNode[] {
  if (!text) return [];
  if (depth > 4) return [text];

  const out: React.ReactNode[] = [];
  let pos = 0;
  let seq = 0;

  while (pos < text.length) {
    const rest = text.slice(pos);

    // CommonMark §6.1 inline code span: match exact backtick run length (1, 2, 3...)
    if (rest[0] === '`') {
      let runLen = 0;
      while (runLen < rest.length && rest[runLen] === '`') {
        runLen++;
      }
      let scan = runLen;
      let closeStart = -1;
      while (scan < rest.length) {
        if (rest[scan] === '`') {
          let closeLen = 0;
          while (scan + closeLen < rest.length && rest[scan + closeLen] === '`') {
            closeLen++;
          }
          if (closeLen === runLen) {
            closeStart = scan;
            break;
          }
          scan += closeLen;
        } else {
          scan++;
        }
      }
      if (closeStart !== -1) {
        let codeText = rest.slice(runLen, closeStart).replace(/\n/g, ' ');
        // CommonMark §6.1: strip a single leading + trailing space when both present and non-all-spaces
        if (
          codeText.length >= 2 &&
          codeText.startsWith(' ') &&
          codeText.endsWith(' ') &&
          /[^ ]/.test(codeText)
        ) {
          codeText = codeText.slice(1, -1);
        }
        out.push(
          <code
            key={`${keyPrefix}-c-${seq++}`}
            className="mono"
            style={{
              padding: '1px 5px',
              borderRadius: 4,
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border-hairline)',
              fontSize: 'var(--text-sm)',
              color: 'var(--accent-text)',
            }}
          >
            {codeText}
          </code>,
        );
        pos += closeStart + runLen;
        continue;
      }
      // Unclosed backtick run (including mid-stream `` or ```): render atomically as plain text
      out.push(rest.slice(0, runLen));
      pos += runLen;
      continue;
    }

    // Backslash punctuation escapes (\$ -> $, \\, \*, \_, \|, \[, \], \~) & inline \(...\) math
    if (rest[0] === '\\') {
      if (rest.length >= 2 && ESCAPABLE_INLINE_PUNCT.has(rest[1])) {
        out.push(rest[1]);
        pos += 2;
        continue;
      }
      if (rest[1] === '(') {
        const mathSpan = matchInlineMathSpan(text, pos);
        if (mathSpan) {
          out.push(
            <span
              key={`${keyPrefix}-mi-${seq++}`}
              className="md-math-inline"
              dangerouslySetInnerHTML={{ __html: renderMathHtml(mathSpan.tex, false) }}
            />,
          );
          pos = mathSpan.rawEnd;
          continue;
        }
        // Unclosed \( during streaming: render atomically as plain text
        out.push('\\(');
        pos += 2;
        continue;
      }
      out.push('\\');
      pos += 1;
      continue;
    }

    // Inline math: $$...$$ and strict currency-safe $...$
    if (rest[0] === '$') {
      if (rest.startsWith('$$')) {
        const mathSpan = matchInlineMathSpan(text, pos);
        if (mathSpan) {
          out.push(
            <span
              key={`${keyPrefix}-md-${seq++}`}
              className="md-math-inline md-math-inline-display"
              dangerouslySetInnerHTML={{ __html: renderMathHtml(mathSpan.tex, true) }}
            />,
          );
          pos = mathSpan.rawEnd;
          continue;
        }
        let run = 0;
        while (run < rest.length && rest[run] === '$') run++;
        out.push(rest.slice(0, run));
        pos += run;
        continue;
      }
      const mathSpan = matchInlineMathSpan(text, pos);
      if (mathSpan) {
        out.push(
          <span
            key={`${keyPrefix}-m-${seq++}`}
            className="md-math-inline"
            dangerouslySetInnerHTML={{ __html: renderMathHtml(mathSpan.tex, false) }}
          />,
        );
        pos = mathSpan.rawEnd;
        continue;
      }
      out.push('$');
      pos += 1;
      continue;
    }

    // Safe link: [label](url)
    if (rest[0] === '[') {
      const linkMatch = rest.match(/^\[([^\]]+)\]\(([^)\s]+)\)/);
      if (linkMatch) {
        const label = linkMatch[1];
        const safeHref = sanitizeSafeUrl(linkMatch[2]);
        if (safeHref) {
          out.push(
            <a
              key={`${keyPrefix}-a-${seq++}`}
              href={safeHref}
              target="_blank"
              rel="noopener noreferrer"
              style={{ color: 'var(--accent-text)', textDecoration: 'underline' }}
            >
              {renderInline(label, `${keyPrefix}-al-${seq}`, depth + 1)}
            </a>,
          );
        } else {
          out.push(<span key={`${keyPrefix}-ua-${seq++}`}>{label}</span>);
        }
        pos += linkMatch[0].length;
        continue;
      }
    }

    // Bold+Italic: ***text***
    if (rest.startsWith('***')) {
      const closeIdx = findClosingInlineDelim(text, pos, '***');
      if (closeIdx !== -1) {
        out.push(
          <strong key={`${keyPrefix}-bi3-${seq++}`} style={{ fontWeight: 650 }}>
            <em>{renderInline(text.slice(pos + 3, closeIdx), `${keyPrefix}-bi3i-${seq}`, depth + 1)}</em>
          </strong>,
        );
        pos = closeIdx + 3;
        continue;
      }
      // Consume entire run atomically so unclosed *** never fragments mid-stream
      let run = 0;
      while (run < rest.length && rest[run] === '*') run++;
      out.push(rest.slice(0, run));
      pos += run;
      continue;
    }

    // Bold: **text** or __text__ (unclosed runs consumed atomically to prevent **bold* -> *<em>bold</em>)
    if (rest.startsWith('**') || rest.startsWith('__')) {
      const delim = rest.startsWith('**') ? '**' : '__';
      const closeIdx = findClosingInlineDelim(text, pos, delim);
      if (closeIdx !== -1) {
        out.push(
          <strong key={`${keyPrefix}-b-${seq++}`} style={{ fontWeight: 650 }}>
            {renderInline(text.slice(pos + 2, closeIdx), `${keyPrefix}-bi-${seq}`, depth + 1)}
          </strong>,
        );
        pos = closeIdx + 2;
        continue;
      }
      const ch = delim[0];
      let run = 0;
      while (run < rest.length && rest[run] === ch) run++;
      out.push(rest.slice(0, run));
      pos += run;
      continue;
    }

    // Strikethrough: ~~text~~ (unclosed ~~ consumed atomically)
    if (rest.startsWith('~~')) {
      const closeIdx = findClosingInlineDelim(text, pos, '~~');
      if (closeIdx !== -1) {
        out.push(
          <del key={`${keyPrefix}-s-${seq++}`} style={{ opacity: 0.75 }}>
            {renderInline(text.slice(pos + 2, closeIdx), `${keyPrefix}-si-${seq}`, depth + 1)}
          </del>,
        );
        pos = closeIdx + 2;
        continue;
      }
      let run = 0;
      while (run < rest.length && rest[run] === '~') run++;
      out.push(rest.slice(0, run));
      pos += run;
      continue;
    }

    // Italic: *text* or _text_ (respects CommonMark intraword underscore preservation)
    if (rest[0] === '*' || rest[0] === '_') {
      const delim = rest[0] === '*' ? '*' : '_';
      const closeIdx = findClosingInlineDelim(text, pos, delim);
      if (closeIdx !== -1) {
        out.push(
          <em key={`${keyPrefix}-i-${seq++}`}>
            {renderInline(text.slice(pos + 1, closeIdx), `${keyPrefix}-ii-${seq}`, depth + 1)}
          </em>,
        );
        pos = closeIdx + 1;
        continue;
      }
      out.push(rest[0]);
      pos += 1;
      continue;
    }

    // Consume plain text until next special token char
    const nextSpecial = rest.search(/[`\\$[*_~]/);
    if (nextSpecial === -1) {
      out.push(rest);
      break;
    }
    if (nextSpecial === 0) {
      out.push(rest[0]);
      pos += 1;
    } else {
      out.push(rest.slice(0, nextSpecial));
      pos += nextSpecial;
    }
  }

  return out;
}

function splitTableRow(row: string): string[] {
  let s = row.trim();
  if (s.startsWith('|')) {
    s = s.slice(1);
  }
  if (s.endsWith('|') && !isEscaped(s, s.length - 1)) {
    s = s.slice(0, -1);
  }

  const cells: string[] = [];
  let buf = '';
  let i = 0;

  while (i < s.length) {
    // Ignore `|` inside balanced inline backtick code spans
    if (s[i] === '`') {
      let runLen = 0;
      while (i + runLen < s.length && s[i + runLen] === '`') runLen++;
      let scan = i + runLen;
      let matchedEnd = -1;
      while (scan < s.length) {
        if (s[scan] === '`') {
          let cLen = 0;
          while (scan + cLen < s.length && s[scan + cLen] === '`') cLen++;
          if (cLen === runLen) {
            matchedEnd = scan + cLen;
            break;
          }
          scan += cLen;
        } else {
          scan++;
        }
      }
      if (matchedEnd !== -1) {
        buf += s.slice(i, matchedEnd);
        i = matchedEnd;
        continue;
      }
      buf += s.slice(i, i + runLen);
      i += runLen;
      continue;
    }

    // Ignore `|` and preserve `\|` norms inside balanced `$...$`, `$$...$$`, and `\(...\)` math
    if (s[i] === '$' || (s[i] === '\\' && s[i + 1] === '(')) {
      const mathSpan = matchInlineMathSpan(s, i);
      if (mathSpan) {
        buf += s.slice(i, mathSpan.rawEnd);
        i = mathSpan.rawEnd;
        continue;
      }
    }

    // Unescape `\|` -> `|` outside code and math
    if (s[i] === '\\' && i + 1 < s.length) {
      if (s[i + 1] === '|') {
        buf += '|';
      } else {
        buf += s[i] + s[i + 1];
      }
      i += 2;
      continue;
    }

    if (s[i] === '|') {
      cells.push(buf.trim());
      buf = '';
      i += 1;
      continue;
    }

    buf += s[i];
    i += 1;
  }

  cells.push(buf.trim());
  return cells;
}

function isTableSeparator(row: string): boolean {
  const trimmed = row.trim();
  if (!trimmed.includes('-') || !trimmed.includes('|')) return false;
  const cells = splitTableRow(trimmed);
  return cells.length > 0 && cells.every((c) => /^:?-{1,}:?$/.test(c));
}

function parseAlignments(sepRow: string): Array<'left' | 'center' | 'right'> {
  return splitTableRow(sepRow).map((cell) => {
    const left = cell.startsWith(':');
    const right = cell.endsWith(':');
    if (left && right) return 'center';
    if (right) return 'right';
    return 'left';
  });
}

interface FenceOpen {
  fenceChar: '`' | '~';
  fenceLen: number;
  lang: string;
}

/**
 * CommonMark §4.5 fenced code block opener:
 * - 0-3 leading spaces followed by >=3 backticks or tildes
 * - For backtick fences, the info string MUST NOT contain any backtick (otherwise it's inline code).
 */
function matchFenceOpen(line: string): FenceOpen | null {
  const m = line.match(/^ {0,3}(`{3,}|~{3,})([^\n]*)$/);
  if (!m) return null;
  const fence = m[1];
  const fenceChar = fence[0] as '`' | '~';
  const info = m[2];
  if (fenceChar === '`' && info.includes('`')) {
    return null;
  }
  return {
    fenceChar,
    fenceLen: fence.length,
    lang: info.trim().split(/\s+/)[0] || '',
  };
}

function isPartialClosingFence(line: string, fenceChar: '`' | '~', fenceLen: number): boolean {
  const m = line.match(/^ {0,3}(`+|~+)[ \t]*$/);
  if (!m) return false;
  return m[1][0] === fenceChar && m[1].length >= 1 && m[1].length < fenceLen;
}

function findUnescapedDoubleDollar(str: string, from = 0): number {
  let k = from;
  while (k + 1 < str.length) {
    if (str[k] === '$' && str[k + 1] === '$' && !isEscaped(str, k)) {
      return k;
    }
    k++;
  }
  return -1;
}

function findUnescapedCloseBracketMath(str: string, from = 0): number {
  let k = from;
  while (k < str.length) {
    if (str[k] === ']' && isEscaped(str, k)) {
      return k - 1;
    }
    k++;
  }
  return -1;
}

type BlockMathParseResult =
  | { kind: 'rendered'; tex: string; nextIdx: number }
  | { kind: 'streaming'; raw: string; nextIdx: number };

/**
 * Parse single-line & multi-line `$$...$$` and `\[...\]` display math blocks.
 * When `isStreaming` and the block is not yet closed, emits `kind: 'streaming'`
 * so the caller renders a sleek muted monospace preview without red KaTeX error flash.
 */
function tryParseBlockMath(
  lines: string[],
  startIdx: number,
  isStreaming: boolean,
): BlockMathParseResult | null {
  const trimmed = lines[startIdx].trim();
  if (!trimmed) return null;

  // 1. $$ ... $$ display math
  if (trimmed.startsWith('$$') && trimmed[2] !== '$') {
    if (trimmed === '$$') {
      const buf: string[] = [];
      let j = startIdx + 1;
      while (j < lines.length) {
        if (matchFenceOpen(lines[j])) {
          return null;
        }
        const curTrim = lines[j].trim();
        if (!curTrim) {
          if (!isStreaming) return null;
          buf.push(lines[j]);
          j++;
          continue;
        }
        if (curTrim === '$$') {
          const tex = buf.filter((l) => l.trim() !== '').join('\n').trim();
          return { kind: 'rendered', tex, nextIdx: j + 1 };
        }
        const closePos = findUnescapedDoubleDollar(curTrim, 0);
        if (closePos !== -1 && closePos === curTrim.length - 2) {
          if (closePos > 0) buf.push(curTrim.slice(0, closePos));
          const tex = buf.filter((l) => l.trim() !== '').join('\n').trim();
          return { kind: 'rendered', tex, nextIdx: j + 1 };
        }
        buf.push(lines[j]);
        j++;
      }
      if (!isStreaming) {
        return null;
      }
      const rawPreview = buf.join('\n');
      return {
        kind: 'streaming',
        raw: rawPreview.trim() ? rawPreview : '$$',
        nextIdx: lines.length,
      };
    }

    const afterOpen = trimmed.slice(2);
    const sameLineClose = findUnescapedDoubleDollar(afterOpen, 0);
    if (sameLineClose !== -1) {
      if (sameLineClose === afterOpen.length - 2) {
        const inner = afterOpen.slice(0, sameLineClose).trim();
        return inner.length > 0
          ? { kind: 'rendered', tex: inner, nextIdx: startIdx + 1 }
          : null;
      }
      // Mid-line closing `$$` followed by text/another math span -> let inline parser handle it
      return null;
    }

    const buf: string[] = [afterOpen];
    let j = startIdx + 1;
    while (j < lines.length && lines[j].trim() !== '') {
      if (matchFenceOpen(lines[j])) {
        return null;
      }
      const curTrim = lines[j].trim();
      if (curTrim === '$$') {
        return { kind: 'rendered', tex: buf.join('\n').trim(), nextIdx: j + 1 };
      }
      const closePos = findUnescapedDoubleDollar(curTrim, 0);
      if (closePos !== -1) {
        if (closePos === curTrim.length - 2) {
          if (closePos > 0) buf.push(curTrim.slice(0, closePos));
          return { kind: 'rendered', tex: buf.join('\n').trim(), nextIdx: j + 1 };
        }
        return null;
      }
      buf.push(lines[j]);
      j++;
    }
    if (isStreaming && j === lines.length) {
      return { kind: 'streaming', raw: buf.join('\n'), nextIdx: lines.length };
    }
    return null;
  }

  // 2. \[ ... \] display math
  if (trimmed.startsWith('\\[')) {
    if (trimmed === '\\[') {
      const buf: string[] = [];
      let j = startIdx + 1;
      while (j < lines.length) {
        if (matchFenceOpen(lines[j])) {
          return null;
        }
        const curTrim = lines[j].trim();
        if (!curTrim) {
          if (!isStreaming) return null;
          buf.push(lines[j]);
          j++;
          continue;
        }
        if (curTrim === '\\]') {
          const tex = buf.filter((l) => l.trim() !== '').join('\n').trim();
          return { kind: 'rendered', tex, nextIdx: j + 1 };
        }
        const closePos = findUnescapedCloseBracketMath(curTrim, 0);
        if (closePos !== -1 && closePos === curTrim.length - 2) {
          if (closePos > 0) buf.push(curTrim.slice(0, closePos));
          const tex = buf.filter((l) => l.trim() !== '').join('\n').trim();
          return { kind: 'rendered', tex, nextIdx: j + 1 };
        }
        buf.push(lines[j]);
        j++;
      }
      if (!isStreaming) {
        return null;
      }
      const rawPreview = buf.join('\n');
      return {
        kind: 'streaming',
        raw: rawPreview.trim() ? rawPreview : '\\[',
        nextIdx: lines.length,
      };
    }

    const afterOpen = trimmed.slice(2);
    const sameLineClose = findUnescapedCloseBracketMath(afterOpen, 0);
    if (sameLineClose !== -1) {
      if (sameLineClose === afterOpen.length - 2) {
        const inner = afterOpen.slice(0, sameLineClose).trim();
        return inner.length > 0
          ? { kind: 'rendered', tex: inner, nextIdx: startIdx + 1 }
          : null;
      }
      // e.g. `\[1\] Reference one` -> escaped bracket prose, NOT block math
      return null;
    }

    const buf: string[] = [afterOpen];
    let j = startIdx + 1;
    while (j < lines.length && lines[j].trim() !== '') {
      if (matchFenceOpen(lines[j])) {
        return null;
      }
      const curTrim = lines[j].trim();
      if (curTrim === '\\]') {
        return { kind: 'rendered', tex: buf.join('\n').trim(), nextIdx: j + 1 };
      }
      const closePos = findUnescapedCloseBracketMath(curTrim, 0);
      if (closePos !== -1) {
        if (closePos === curTrim.length - 2) {
          if (closePos > 0) buf.push(curTrim.slice(0, closePos));
          return { kind: 'rendered', tex: buf.join('\n').trim(), nextIdx: j + 1 };
        }
        return null;
      }
      buf.push(lines[j]);
      j++;
    }
    if (isStreaming && j === lines.length) {
      return { kind: 'streaming', raw: buf.join('\n'), nextIdx: lines.length };
    }
    return null;
  }

  return null;
}

function renderBlocks(
  markdown: string,
  prefix: string,
  depth = 0,
  isStreaming = false,
): React.ReactNode[] {
  if (depth > 3) return [<p key={`${prefix}-p0`}>{markdown}</p>];

  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const nodes: React.ReactNode[] = [];
  let i = 0;
  let seq = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block (``` or ~~~) honoring CommonMark §4.5
    const fenceOpen = matchFenceOpen(line);
    if (fenceOpen) {
      const { fenceChar, fenceLen, lang } = fenceOpen;
      const buf: string[] = [];
      i += 1;
      while (i < lines.length) {
        const curLine = lines[i];
        const closeMatch = curLine.match(/^ {0,3}(`{3,}|~{3,})[ \t]*$/);
        if (closeMatch && closeMatch[1][0] === fenceChar && closeMatch[1].length >= fenceLen) {
          i += 1;
          break;
        }
        // While streaming, hide a partial closing fence prefix (e.g. `` on the final line) to prevent flicker
        if (
          isStreaming &&
          i === lines.length - 1 &&
          isPartialClosingFence(curLine, fenceChar, fenceLen)
        ) {
          i += 1;
          break;
        }
        buf.push(curLine);
        i += 1;
      }
      nodes.push(<CodeBlock key={`${prefix}-code-${seq++}`} language={lang} code={buf.join('\n')} />);
      continue;
    }

    // Block math (`$$...$$` and `\[...\]`, single-line & multi-line)
    const blockMath = tryParseBlockMath(lines, i, isStreaming);
    if (blockMath) {
      if (blockMath.kind === 'streaming') {
        nodes.push(
          <div key={`${prefix}-maths-${seq++}`} className="md-math-streaming">
            {blockMath.raw}
          </div>,
        );
      } else {
        nodes.push(
          <div
            key={`${prefix}-mathb-${seq++}`}
            className="md-math-display"
            dangerouslySetInnerHTML={{ __html: renderMathHtml(blockMath.tex, true) }}
          />,
        );
      }
      i = blockMath.nextIdx;
      continue;
    }

    // ATX heading (CommonMark §4.2: only strip trailing `#` when preceded by whitespace so `### C#` stays intact)
    const headingMatch = line.match(/^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = renderInline(headingMatch[2], `${prefix}-h-${seq}`);
      const fontSize =
        level === 1
          ? 'var(--text-xl)'
          : level === 2
            ? 'var(--text-lg)'
            : level === 3
              ? 'var(--text-md)'
              : 'var(--text-sm)';
      const commonStyle: React.CSSProperties = {
        margin: level <= 2 ? '14px 0 6px' : '10px 0 4px',
        fontSize,
        fontWeight: 650,
        lineHeight: 1.35,
        color: 'var(--text-primary)',
      };
      if (level === 1) nodes.push(<h1 key={`${prefix}-h-${seq++}`} style={commonStyle}>{content}</h1>);
      else if (level === 2) nodes.push(<h2 key={`${prefix}-h-${seq++}`} style={commonStyle}>{content}</h2>);
      else if (level === 3) nodes.push(<h3 key={`${prefix}-h-${seq++}`} style={commonStyle}>{content}</h3>);
      else nodes.push(<h4 key={`${prefix}-h-${seq++}`} style={commonStyle}>{content}</h4>);
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^\s*([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
      nodes.push(
        <hr
          key={`${prefix}-hr-${seq++}`}
          style={{
            border: 'none',
            borderTop: '1px solid var(--border-hairline)',
            margin: '14px 0',
          }}
        />,
      );
      i += 1;
      continue;
    }

    // GFM Table
    if (trimmed.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(line);
      const aligns = parseAlignments(lines[i + 1]);
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      nodes.push(
        <div
          key={`${prefix}-tbl-${seq++}`}
          style={{
            overflowX: 'auto',
            margin: '10px 0',
            border: '1px solid var(--border-hairline)',
            borderRadius: 'var(--r-md)',
          }}
        >
          <table className="data-table">
            <thead>
              <tr>
                {headers.map((h, ci) => (
                  <th key={ci} style={{ textAlign: aligns[ci] || 'left' }}>
                    {renderInline(h, `${prefix}-th-${seq}-${ci}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {headers.map((_, ci) => (
                    <td key={ci} style={{ textAlign: aligns[ci] || 'left' }}>
                      {renderInline(r[ci] ?? '', `${prefix}-td-${seq}-${ri}-${ci}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Blockquote
    if (/^\s*>/.test(line)) {
      const qLines: string[] = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i += 1;
      }
      nodes.push(
        <blockquote
          key={`${prefix}-bq-${seq++}`}
          style={{
            margin: '8px 0',
            padding: '6px 14px',
            borderLeft: '3px solid var(--border-strong)',
            background: 'var(--bg-sidebar)',
            borderRadius: '0 var(--r-sm) var(--r-sm) 0',
            color: 'var(--text-secondary)',
          }}
        >
          {renderBlocks(qLines.join('\n'), `${prefix}-bqi-${seq}`, depth + 1, isStreaming)}
        </blockquote>,
      );
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*+]\s+/, ''));
        i += 1;
      }
      nodes.push(
        <ul
          key={`${prefix}-ul-${seq++}`}
          style={{
            margin: '6px 0',
            paddingLeft: 22,
            display: 'flex',
            flexDirection: 'column',
            gap: 4,
          }}
        >
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item, `${prefix}-uli-${seq}-${idx}`)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // Ordered list
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+[.)]\s+/, ''));
        i += 1;
      }
      nodes.push(
        <ol
          key={`${prefix}-ol-${seq++}`}
          style={{
            margin: '6px 0',
            paddingLeft: 22,
            display: 'flex',
            flexDirection: 'column',
            gap: 4,
          }}
        >
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item, `${prefix}-oli-${seq}-${idx}`)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // Paragraph (stop at next block marker)
    const pLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !matchFenceOpen(lines[i]) &&
      !tryParseBlockMath(lines, i, isStreaming) &&
      !/^ {0,3}(#{1,6})[ \t]+/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)]\s+/.test(lines[i]) &&
      !/^\s*>/.test(lines[i]) &&
      !/^\s*([-*_])(?:\s*\1){2,}\s*$/.test(lines[i])
    ) {
      if (lines[i].includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        break;
      }
      pLines.push(lines[i]);
      i += 1;
    }
    if (pLines.length === 0 && i < lines.length) {
      pLines.push(lines[i]);
      i += 1;
    }
    nodes.push(
      <p
        key={`${prefix}-p-${seq++}`}
        style={{
          margin: '6px 0',
          lineHeight: 1.65,
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
        }}
      >
        {pLines.map((pl, idx) => (
          <React.Fragment key={idx}>
            {renderInline(pl, `${prefix}-pl-${seq}-${idx}`)}
            {idx < pLines.length - 1 ? '\n' : null}
          </React.Fragment>
        ))}
      </p>,
    );
  }

  return nodes;
}

export interface MarkdownRendererProps {
  content: string;
  className?: string;
  isStreaming?: boolean;
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({
  content,
  className,
  isStreaming = false,
}) => {
  const rendered = useMemo(
    () => renderBlocks(content || '', 'md', 0, isStreaming),
    [content, isStreaming],
  );

  return (
    <div
      className={className}
      style={{
        fontSize: 'var(--text-md)',
        lineHeight: 1.65,
        color: 'var(--text-primary)',
        minWidth: 0,
        wordBreak: 'break-word',
      }}
    >
      {rendered}
    </div>
  );
};
