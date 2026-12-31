window.__ModuleLoader__.load({
  id: "sm75-brand",
  factory: (require) => {
    const React = require("react");
    const h = React.createElement;
    const WELCOME_NOTICE_SETTINGS_NAMESPACE = "ui-settings-general";
    const WELCOME_NOTICE_ACK_FIELD = "welcomeNoticeVersion";
    const WELCOME_NOTICE_VERSION = "2026-09-28.1";

    let ctx;
    let activePanel = null;
    let desiredTheme = null;
    let lastPostedStateKey = null;
    let lastPostedSessionsKey = null;
    let rightSidebarOpen = false;
    let localeEnforced = false;
    let sessionsDebounceTimer = null;

    const emit = (name, detail) => document.dispatchEvent(new CustomEvent(name, {detail}));

    function optionalScrollHandoff() {
      return typeof sm75CreateScrollHandoff === "function" ? sm75CreateScrollHandoff() : null;
    }

    function isEmbedded() {
      if (typeof globalThis.__SM75_EMBEDDED__ === "boolean") {
        return globalThis.__SM75_EMBEDDED__;
      }
      try {
        return window.self !== window.top;
      } catch {
        return true;
      }
    }

    function clampFontPx(raw) {
      const n = Number(raw);
      if (!Number.isFinite(n)) return null;
      const rounded = Math.round(n);
      if (rounded < 12 || rounded > 17) return null;
      return rounded;
    }

    function readStoredTheme() {
      try {
        const v = globalThis.localStorage?.getItem("sm75.theme")
          || globalThis.localStorage?.getItem("sm75-color-mode");
        return v === "dark" || v === "light" ? v : null;
      } catch {
        return null;
      }
    }

    function writeStoredTheme(mode) {
      try {
        globalThis.localStorage?.setItem("sm75.theme", mode);
        globalThis.localStorage?.setItem("sm75-color-mode", mode);
      } catch {}
    }

    function readStoredFontPx() {
      try {
        const raw = globalThis.localStorage?.getItem("sm75.fontPx")
          || globalThis.localStorage?.getItem("sm75-font-size");
        return clampFontPx(raw);
      } catch {
        return null;
      }
    }

    function writeStoredFontPx(px) {
      try {
        globalThis.localStorage?.setItem("sm75.fontPx", String(px));
        globalThis.localStorage?.setItem("sm75-font-size", String(px));
      } catch {}
    }

    function applyFontPx(rawPx, rawScale) {
      const px = clampFontPx(rawPx);
      const scale = px !== null
        ? px / 14
        : (typeof rawScale === "number" && Number.isFinite(rawScale) && rawScale >= 0.8 && rawScale <= 1.3
            ? rawScale
            : null);
      if (scale === null) return;
      const prevScale = document.documentElement.style.getPropertyValue("--ui-fs");
      const nextScale = String(scale);
      if (px !== null) {
        document.documentElement.style.setProperty("--ui-font-px", `${px}px`);
        writeStoredFontPx(px);
      }
      document.documentElement.style.setProperty("--ui-fs", nextScale);
      if (prevScale !== nextScale) {
        emit("sm75-font-scale-change", scale);
      }
    }

    function applyDomTheme(mode) {
      const root = document.documentElement;
      root.setAttribute("data-theme", mode);
      if (mode === "dark") {
        root.setAttribute("data-ds-dark-theme", "true");
      } else {
        root.removeAttribute("data-ds-dark-theme");
      }
      root.style.colorScheme = mode;
      root.style.backgroundColor = mode === "light" ? "#f6f8fa" : "#0b0e14";
    }

    function applyThemeMode(mode, {forceSetTheme = false, persist = true} = {}) {
      if (mode !== "dark" && mode !== "light") return;
      desiredTheme = mode;
      applyDomTheme(mode);
      if (persist) writeStoredTheme(mode);
      try {
        if (ctx?.theme?.setTheme) {
          const current = ctx.theme.getTheme?.()?.active?.colorScheme;
          if (forceSetTheme || current !== mode) {
            ctx.theme.setTheme(mode);
          }
        }
      } catch {}
      emit("sm75-set-theme", mode);
    }

    function postToHost(payload) {
      if (!isEmbedded()) return;
      try {
        window.parent.postMessage(payload, window.location.origin);
      } catch {}
    }

    function listPanels() {
      try {
        return ctx.slots.entries("sidebar.panellist")
          .map(e => ({
            id: typeof e.options?.id === "string" ? e.options.id : "",
            label: typeof e.options?.label === "function" ? e.options.label() : (e.options?.label ?? ""),
          }))
          .filter(p => p.id);
      } catch {
        return [];
      }
    }

    function getActivePanelId() {
      try {
        if (ctx?.layout?.panelInfo?.getSnapshot) {
          const id = ctx.layout.panelInfo.getSnapshot()?.activePanelId;
          return typeof id === "string" && id ? id : null;
        }
      } catch {}
      return typeof activePanel === "string" && activePanel ? activePanel : null;
    }

    function getSidebarCollapsed() {
      if (isEmbedded()) return true;
      try {
        const candidates = [
          ctx?.layout?.sidebarInfo?.getSnapshot?.()?.collapsed,
          ctx?.layout?.leftSidebar?.getSnapshot?.()?.collapsed,
          ctx?.layout?.getSnapshot?.()?.sidebarCollapsed,
          ctx?.layout?.sidebarCollapsed,
        ];
        for (const val of candidates) {
          if (typeof val === "boolean") return val;
        }
      } catch {}
      try {
        const toggleBtn = document.querySelector('[data-slot="sidebar.left.toggle"] button, [data-slot="sidebar.left.toggle"][role="button"]');
        if (toggleBtn) {
          const expanded = toggleBtn.getAttribute("aria-expanded");
          if (expanded === "false") return true;
          if (expanded === "true") return false;
        }
        const sidebarEl = document.querySelector('aside, [data-sidebar="left"], [data-slot="sidebar.workspaces"]')?.closest("aside, nav, [data-sidebar]");
        if (sidebarEl) {
          if (sidebarEl.getAttribute("data-collapsed") === "true" || sidebarEl.getAttribute("data-state") === "collapsed") {
            return true;
          }
          const rect = sidebarEl.getBoundingClientRect();
          if (rect.width > 0 && rect.width < 80) return true;
        }
      } catch {}
      return false;
    }

    function getRightSidebarOpen() {
      try {
        const snapRightbar = ctx?.layout?.rightbarInfo?.getSnapshot?.();
        if (snapRightbar && typeof snapRightbar === "object") {
          if (typeof snapRightbar.open === "boolean") return snapRightbar.open;
          if (typeof snapRightbar.visible === "boolean") return snapRightbar.visible;
          if (typeof snapRightbar.collapsed === "boolean") return !snapRightbar.collapsed;
          if (snapRightbar.track || snapRightbar.activeTrack) return true;
        }
        const snapRight = ctx?.layout?.rightSidebar?.getSnapshot?.();
        if (snapRight && typeof snapRight === "object") {
          if (typeof snapRight.open === "boolean") return snapRight.open;
          if (typeof snapRight.visible === "boolean") return snapRight.visible;
          if (typeof snapRight.collapsed === "boolean") return !snapRight.collapsed;
        }
        const layoutSnap = ctx?.layout?.getSnapshot?.();
        if (layoutSnap && typeof layoutSnap === "object") {
          if (typeof layoutSnap.rightbarOpen === "boolean") return layoutSnap.rightbarOpen;
          if (typeof layoutSnap.rightSidebarOpen === "boolean") return layoutSnap.rightSidebarOpen;
        }
        if (typeof ctx?.layout?.rightbarOpen === "boolean") return ctx.layout.rightbarOpen;
      } catch {}
      try {
        const rightEl = document.querySelector('[data-sidebar="right"]');
        if (rightEl) {
          if (rightEl.getAttribute("data-collapsed") === "true" || rightEl.getAttribute("data-state") === "collapsed") {
            return false;
          }
          const rect = rightEl.getBoundingClientRect();
          const style = window.getComputedStyle(rightEl);
          if (style.display !== "none" && style.visibility !== "hidden" && rect.width > 24) {
            return true;
          }
          return false;
        }
      } catch {}
      return Boolean(rightSidebarOpen);
    }

    function ensureChineseLocale() {
      try {
        if (document.documentElement.lang !== "zh-CN") {
          document.documentElement.lang = "zh-CN";
        }
      } catch {}
      if (localeEnforced) return;
      try {
        const localeSvc = ctx?.get?.("locale") || ctx?.locale;
        if (localeSvc && typeof localeSvc.setLocale === "function") {
          const current =
            localeSvc.getLocale?.()
            ?? localeSvc.locale?.getSnapshot?.()
            ?? localeSvc.getSnapshot?.()?.locale
            ?? localeSvc.current
            ?? localeSvc.preference;
          localeEnforced = true;
          if (current !== "zh") {
            localeSvc.setLocale("zh");
          }
        }
      } catch {}
    }

    function firstNonEmptyString(...vals) {
      for (const val of vals) {
        if (typeof val === "string") {
          const trimmed = val.trim();
          if (trimmed) return trimmed;
        }
      }
      return "";
    }

    function normalizeClientTimestamp(val) {
      const normalizeNum = n => {
        if (!Number.isFinite(n) || n <= 0) return 0;
        return n < 1e12 ? Math.round(n * 1000) : Math.round(n);
      };
      if (typeof val === "number") return normalizeNum(val);
      if (val instanceof Date) return normalizeNum(val.getTime());
      if (typeof val === "string") {
        const trimmed = val.trim();
        if (!trimmed) return 0;
        const asNum = Number(trimmed);
        if (Number.isFinite(asNum)) return normalizeNum(asNum);
        const parsed = Date.parse(trimmed);
        if (Number.isFinite(parsed)) return normalizeNum(parsed);
      }
      return 0;
    }

    function collectClientWorkspacesSnapshot() {
      try {
        const wsSvc = ctx?.get?.("workspaces") || ctx?.workspaces;
        if (!wsSvc) return null;
        return wsSvc.list?.getSnapshot?.() ?? wsSvc.getSnapshot?.() ?? null;
      } catch {
        return null;
      }
    }

    function resolveDefaultWorkspaceId() {
      try {
        const uiWs = ctx?.get?.("uiWorkspace") || ctx?.uiWorkspace;
        const fromUi =
          uiWs?.activeWorkspaceId
          ?? uiWs?.getActiveWorkspaceId?.()
          ?? uiWs?.currentWorkspaceId;
        if (typeof fromUi === "string" && fromUi.trim()) return fromUi.trim();
      } catch {}
      const snap = collectClientWorkspacesSnapshot();
      if (!snap || typeof snap !== "object") return undefined;
      for (const direct of [snap.activeWorkspaceId, snap.currentWorkspaceId, snap.defaultWorkspaceId]) {
        if (typeof direct === "string" && direct.trim()) return direct.trim();
      }
      const entries = [];
      if (snap.byId instanceof Map) {
        for (const [k, v] of snap.byId.entries()) entries.push([String(k), v]);
      } else if (snap.byId && typeof snap.byId === "object") {
        for (const [k, v] of Object.entries(snap.byId)) entries.push([String(k), v]);
      } else if (Array.isArray(snap.items)) {
        for (const ws of snap.items) entries.push([String(ws?.id ?? ""), ws]);
      } else if (Array.isArray(snap.workspaces)) {
        for (const ws of snap.workspaces) entries.push([String(ws?.id ?? ""), ws]);
      } else if (Array.isArray(snap)) {
        for (const ws of snap) entries.push([String(ws?.id ?? ""), ws]);
      }
      const preferred = entries.find(([, ws]) => ws && (ws.isDefault || ws.active || ws.current));
      if (preferred) {
        const id = String(preferred[1]?.id ?? preferred[0] ?? "").trim();
        if (id) return id;
      }
      for (const [key, ws] of entries) {
        const id = String(ws?.id ?? key ?? "").trim();
        if (id) return id;
      }
      return undefined;
    }

    function collectClientArchivedIds() {
      const archived = new Set();
      const addMany = val => {
        if (!val) return;
        if (val instanceof Set || Array.isArray(val)) {
          for (const item of val) {
            if (typeof item === "string" && item.trim()) archived.add(item.trim());
          }
        }
      };
      const snap = collectClientWorkspacesSnapshot();
      if (!snap || typeof snap !== "object") return archived;
      addMany(snap.archivedSessionIds);
      const visitWs = ws => {
        if (!ws || typeof ws !== "object") return;
        addMany(ws.archivedSessionIds);
      };
      if (snap.byId instanceof Map) {
        for (const ws of snap.byId.values()) visitWs(ws);
      } else if (snap.byId && typeof snap.byId === "object") {
        for (const ws of Object.values(snap.byId)) visitWs(ws);
      }
      if (Array.isArray(snap.items)) snap.items.forEach(visitWs);
      if (Array.isArray(snap.workspaces)) snap.workspaces.forEach(visitWs);
      if (Array.isArray(snap)) snap.forEach(visitWs);
      return archived;
    }

    function readClientSessions() {
      const archivedIds = collectClientArchivedIds();
      let activeSessionId = null;
      const sessions = [];
      try {
        const sessionsSvc = ctx?.get?.("sessions") || ctx?.sessions;
        const snap = sessionsSvc?.list?.getSnapshot?.() ?? sessionsSvc?.getSnapshot?.();
        if (!snap || typeof snap !== "object") {
          return {activeSessionId: null, sessions: []};
        }
        const entries = [];
        if (snap.byId instanceof Map) {
          for (const [k, v] of snap.byId.entries()) entries.push([String(k), v]);
        } else if (snap.byId && typeof snap.byId === "object") {
          for (const [k, v] of Object.entries(snap.byId)) entries.push([String(k), v]);
        } else if (Array.isArray(snap.items)) {
          for (const row of snap.items) entries.push([firstNonEmptyString(row?.id, row?.header?.id, row?.sessionId), row]);
        } else if (Array.isArray(snap.sessions)) {
          for (const row of snap.sessions) entries.push([firstNonEmptyString(row?.id, row?.header?.id, row?.sessionId), row]);
        } else if (Array.isArray(snap)) {
          for (const row of snap) entries.push([firstNonEmptyString(row?.id, row?.header?.id, row?.sessionId), row]);
        }

        const seen = new Set();
        let bestActiveScore = -1;
        for (const [key, row] of entries) {
          if (!row || typeof row !== "object") continue;
          const header = row.header && typeof row.header === "object" ? row.header : {};
          const id = firstNonEmptyString(row.id, header.id, row.sessionId, key);
          if (!id || seen.has(id)) continue;
          seen.add(id);

          const rawTitle = firstNonEmptyString(
            row.title,
            header.title,
            row.projectionValues?.title,
            row.projection?.title,
            row.metadata?.title,
            row.name,
            row.summary,
          )
            .replace(/[\0\r\n]+/g, " ")
            .trim();
          const titleChars = Array.from(rawTitle);
          const title = titleChars.length > 200 ? titleChars.slice(0, 200).join("") : rawTitle;
          const createdAt = normalizeClientTimestamp(
            row.createdAt ?? header.createdAt ?? header.timestamp ?? row.timestamp ?? row.ctime,
          );
          const updatedAt = normalizeClientTimestamp(
            row.updatedAt ?? header.updatedAt ?? row.lastModifiedAt ?? row.lastMessageAt ?? row.mtime ?? createdAt,
          ) || createdAt;
          const retainedMain = Number(row.retainedBy?.mainView ?? 0);
          const active = (Number.isFinite(retainedMain) && retainedMain > 0) || Boolean(row.active);
          const archived = archivedIds.has(id) || Boolean(row.archived ?? header.archived);
          const busy = Boolean(
            row.busy
            ?? row.running
            ?? row.streaming
            ?? (Array.isArray(row.activity) && row.activity.length > 0)
            ?? ((row.activeRuns ?? 0) > 0),
          );
          const rawMsgCount =
            row.messageCount
            ?? header.messageCount
            ?? row.stats?.messageCount
            ?? (Array.isArray(row.messages) ? row.messages.length : 0);
          const messageCount = Number.isFinite(Number(rawMsgCount)) && Number(rawMsgCount) >= 0
            ? Math.floor(Number(rawMsgCount))
            : 0;
          const isBlank = Boolean(row.blank || row.isBlank || row.isEmpty)
            || (!title && messageCount === 0 && !busy);

          if ((archived || isBlank) && !active) continue;

          if (active) {
            const score = (Number.isFinite(retainedMain) && retainedMain > 0 ? retainedMain : 1) * 1e15 + updatedAt;
            if (score > bestActiveScore) {
              bestActiveScore = score;
              activeSessionId = id;
            }
          }

          sessions.push({
            id,
            title,
            createdAt,
            updatedAt,
            archived,
            busy,
            active,
            messageCount,
          });
        }

        sessions.sort((a, b) => {
          const aPrimary = a.updatedAt || a.createdAt || 0;
          const bPrimary = b.updatedAt || b.createdAt || 0;
          if (bPrimary !== aPrimary) return bPrimary - aPrimary;
          if (b.createdAt !== a.createdAt) return b.createdAt - a.createdAt;
          return a.id.localeCompare(b.id);
        });

        if (!activeSessionId) {
          const uiWs = ctx?.get?.("uiWorkspace") || ctx?.uiWorkspace;
          const fallbackActive = snap.activeSessionId ?? uiWs?.activeSessionId ?? null;
          if (typeof fallbackActive === "string" && fallbackActive.trim()) {
            activeSessionId = fallbackActive.trim();
          }
        }
      } catch {
        return {activeSessionId: null, sessions: []};
      }
      return {activeSessionId, sessions};
    }

    function emitSessionsUpdate(force = false) {
      const snapshot = readClientSessions();
      let key = "";
      try {
        key = JSON.stringify(snapshot);
      } catch {
        key = String(Date.now());
      }
      if (!force && key === lastPostedSessionsKey) return;
      lastPostedSessionsKey = key;
      postToHost({
        type: "sm75:sessions-updated",
        activeSessionId: snapshot.activeSessionId,
        sessions: snapshot.sessions,
      });
    }

    function scheduleSessionsEmit(force = false) {
      if (force) {
        if (sessionsDebounceTimer !== null) {
          clearTimeout(sessionsDebounceTimer);
          sessionsDebounceTimer = null;
        }
        emitSessionsUpdate(true);
        return;
      }
      if (sessionsDebounceTimer !== null) clearTimeout(sessionsDebounceTimer);
      sessionsDebounceTimer = setTimeout(() => {
        sessionsDebounceTimer = null;
        emitSessionsUpdate(false);
      }, 150);
    }

    function emitDshState(force = false) {
      const state = {
        activePanelId: getActivePanelId(),
        sidebarCollapsed: getSidebarCollapsed(),
        rightSidebarOpen: getRightSidebarOpen(),
      };
      const key = `${state.activePanelId ?? ""}|${state.sidebarCollapsed ? 1 : 0}|${state.rightSidebarOpen ? 1 : 0}`;
      if (!force && key === lastPostedStateKey) return;
      lastPostedStateKey = key;
      postToHost({type: "sm75:dsh-state", ...state});
    }

    function resolvePanelId(requested) {
      if (requested === null || requested === undefined || requested === "" || requested === "chat" || requested === "conversation") {
        return null;
      }
      const wanted = String(requested).trim();
      const panels = listPanels();
      const exact = panels.find(p => p.id === wanted);
      if (exact) return exact.id;
      const lower = wanted.toLowerCase();
      const stem = lower.endsWith("s") && lower.length > 3 ? lower.slice(0, -1) : lower;
      const partial = panels.find(p => {
        const pid = p.id.toLowerCase();
        return pid === lower || pid.includes(lower) || pid.includes(stem);
      });
      return partial ? partial.id : wanted;
    }

    function selectPanelById(rawId) {
      const id = resolvePanelId(rawId);
      const selected = getActivePanelId();
      if (selected !== id) {
        try {
          ctx?.layout?.selectPanel?.(id);
        } catch {}
        activePanel = id;
      }
      emitDshState();
    }

    function triggerToggleSidebar() {
      const collapsed = getSidebarCollapsed();
      try {
        if (typeof ctx?.layout?.toggleSidebar === "function") {
          ctx.layout.toggleSidebar();
          setTimeout(() => emitDshState(), 60);
          return;
        }
        if (typeof ctx?.layout?.toggleLeftSidebar === "function") {
          ctx.layout.toggleLeftSidebar();
          setTimeout(() => emitDshState(), 60);
          return;
        }
        if (typeof ctx?.layout?.setSidebarCollapsed === "function") {
          ctx.layout.setSidebarCollapsed(!collapsed);
          setTimeout(() => emitDshState(), 60);
          return;
        }
        if (typeof ctx?.layout?.setLeftSidebarCollapsed === "function") {
          ctx.layout.setLeftSidebarCollapsed(!collapsed);
          setTimeout(() => emitDshState(), 60);
          return;
        }
        if (typeof ctx?.layout?.sidebar?.toggle === "function") {
          ctx.layout.sidebar.toggle();
          setTimeout(() => emitDshState(), 60);
          return;
        }
      } catch {}
      try {
        const slotToggle = document.querySelector(
          '[data-slot="sidebar.left.toggle"] button, [data-slot="sidebar.left.toggle"] [role="button"], [data-slot="sidebar.left.toggle"]',
        );
        if (slotToggle && typeof slotToggle.click === "function") {
          slotToggle.click();
          setTimeout(() => emitDshState(), 60);
          return;
        }
        const buttons = document.querySelectorAll("aside button, header button, nav button");
        for (const btn of buttons) {
          const hint = `${btn.getAttribute("aria-label") || ""} ${btn.getAttribute("title") || ""}`;
          if (/sidebar|侧边栏|收起|展开|collapse|expand/i.test(hint)) {
            btn.click();
            setTimeout(() => emitDshState(), 60);
            return;
          }
        }
      } catch {}
    }

    function triggerNewSession(options = {}) {
      if (getActivePanelId() !== null) {
        selectPanelById(null);
      }
      const workspaceId = (typeof options?.workspaceId === "string" && options.workspaceId.trim())
        ? options.workspaceId.trim()
        : resolveDefaultWorkspaceId();
      const uiWorkspace = ctx?.get?.("uiWorkspace") || ctx?.uiWorkspace;
      const uiConversation = ctx?.get?.("uiConversation") || ctx?.uiConversation;
      const sessionsSvc = ctx?.get?.("sessions") || ctx?.sessions;
      let invoked = false;

      if (!invoked && typeof uiWorkspace?.startSession === "function") {
        try {
          const res = workspaceId !== undefined
            ? uiWorkspace.startSession(workspaceId, options?.startOptions)
            : uiWorkspace.startSession();
          Promise.resolve(res).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof uiWorkspace?.openWorkspace === "function" && workspaceId !== undefined) {
        try {
          Promise.resolve(uiWorkspace.openWorkspace(workspaceId)).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof uiConversation?.startNewSession === "function") {
        try {
          Promise.resolve(uiConversation.startNewSession()).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof sessionsSvc?.create === "function") {
        try {
          Promise.resolve(
            sessionsSvc.create(workspaceId !== undefined ? {workspaceId} : {}),
          ).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked) {
        try {
          if (typeof ctx?.layout?.selectSession === "function") {
            ctx.layout.selectSession(null);
          } else if (typeof sessionsSvc?.select === "function") {
            sessionsSvc.select(null);
          }
        } catch {}
      }
      setTimeout(() => {
        emitDshState();
        scheduleSessionsEmit();
      }, 80);
    }

    function triggerSelectSession(sessionId) {
      if (typeof sessionId !== "string" || !sessionId.trim()) return;
      const cleanId = sessionId.trim();
      if (getActivePanelId() !== null) {
        selectPanelById(null);
      }
      const uiWorkspace = ctx?.get?.("uiWorkspace") || ctx?.uiWorkspace;
      const sessionsSvc = ctx?.get?.("sessions") || ctx?.sessions;
      let invoked = false;
      if (!invoked && typeof uiWorkspace?.open === "function") {
        try {
          Promise.resolve(uiWorkspace.open(cleanId)).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof uiWorkspace?.openSession === "function") {
        try {
          Promise.resolve(uiWorkspace.openSession(cleanId)).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof ctx?.layout?.selectSession === "function") {
        try {
          Promise.resolve(ctx.layout.selectSession(cleanId)).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof sessionsSvc?.select === "function") {
        try {
          Promise.resolve(sessionsSvc.select(cleanId)).catch(() => {});
        } catch {}
      }
      setTimeout(() => {
        emitDshState();
        scheduleSessionsEmit();
      }, 80);
    }

    function triggerArchiveSession(sessionId) {
      if (typeof sessionId !== "string" || !sessionId.trim()) return;
      const cleanId = sessionId.trim();
      const uiWorkspace = ctx?.get?.("uiWorkspace") || ctx?.uiWorkspace;
      const workspacesSvc = ctx?.get?.("workspaces") || ctx?.workspaces;
      let invoked = false;
      if (!invoked && typeof uiWorkspace?.archiveSession === "function") {
        try {
          Promise.resolve(uiWorkspace.archiveSession(cleanId)).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof workspacesSvc?.archiveSession === "function") {
        try {
          Promise.resolve(workspacesSvc.archiveSession(cleanId)).catch(() => {});
        } catch {}
      }
      setTimeout(() => scheduleSessionsEmit(), 80);
    }

    function triggerRenameSession(sessionId, title) {
      if (typeof sessionId !== "string" || !sessionId.trim()) return;
      if (typeof title !== "string" || !title.trim()) return;
      const cleanId = sessionId.trim();
      const cleanTitle = title.replace(/[\0\r\n]+/g, " ").trim().slice(0, 200);
      if (!cleanTitle) return;
      const uiWorkspace = ctx?.get?.("uiWorkspace") || ctx?.uiWorkspace;
      const workspacesSvc = ctx?.get?.("workspaces") || ctx?.workspaces;
      const sessionsSvc = ctx?.get?.("sessions") || ctx?.sessions;
      let invoked = false;
      if (!invoked && typeof uiWorkspace?.renameSession === "function") {
        try {
          Promise.resolve(uiWorkspace.renameSession(cleanId, cleanTitle)).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof workspacesSvc?.renameSession === "function") {
        try {
          Promise.resolve(workspacesSvc.renameSession(cleanId, cleanTitle)).catch(() => {});
          invoked = true;
        } catch {}
      }
      if (!invoked && typeof sessionsSvc?.rename === "function") {
        try {
          Promise.resolve(sessionsSvc.rename(cleanId, cleanTitle)).catch(() => {});
        } catch {}
      }
      setTimeout(() => scheduleSessionsEmit(), 80);
    }

    function triggerToggleRightSidebar(options = {}) {
      const currentOpen = getRightSidebarOpen();
      const wantOpen = typeof options?.open === "boolean" ? options.open : !currentOpen;
      const track = typeof options?.track === "string" && options.track.trim()
        ? options.track.trim()
        : "files";
      const fullscreen = Boolean(options?.fullscreen);
      const instant = Boolean(options?.instant);
      let handled = false;
      try {
        if (wantOpen && typeof ctx?.layout?.openRightbar === "function") {
          ctx.layout.openRightbar(track, fullscreen, instant);
          rightSidebarOpen = true;
          handled = true;
        } else if (!wantOpen && typeof ctx?.layout?.closeRightbar === "function") {
          ctx.layout.closeRightbar(instant);
          rightSidebarOpen = false;
          handled = true;
        }
      } catch {}
      if (!handled) {
        try {
          const rightToggle = document.querySelector(
            '[data-slot="sidebar.right.toggle"] button, [data-slot="sidebar.right.toggle"] [role="button"], [data-slot="sidebar.right.toggle"]',
          );
          if (rightToggle && typeof rightToggle.click === "function") {
            if (wantOpen !== currentOpen) {
              rightToggle.click();
            }
            rightSidebarOpen = wantOpen;
          }
        } catch {}
      }
      emitDshState(true);
      setTimeout(() => emitDshState(true), 80);
    }

    function triggerOpenSettings() {
      try {
        if (typeof ctx?.layout?.openSettings === "function") {
          ctx.layout.openSettings();
          return;
        }
        if (typeof ctx?.settings?.open === "function") {
          ctx.settings.open();
          return;
        }
        if (typeof ctx?.uiSettings?.open === "function") {
          ctx.uiSettings.open();
          return;
        }
      } catch {}
      const settingsPanel = listPanels().find(p => /settings/i.test(p.id));
      if (settingsPanel) {
        selectPanelById(settingsPanel.id);
        return;
      }
      try {
        const selectors = [
          '[data-slot="sidebar.settings"] button',
          '[data-slot="sidebar.settings"] [role="button"]',
          '[data-slot="settings.launcher"] button',
          '[data-slot="settings.launcher"] [role="button"]',
        ];
        for (const sel of selectors) {
          const btns = Array.from(document.querySelectorAll(sel));
          if (!btns.length) continue;
          const direct = btns.find(b => /settings|设置/i.test(
            `${b.getAttribute("aria-label") || ""} ${b.getAttribute("title") || ""} ${b.textContent || ""}`,
          ));
          (direct || btns[0]).click();
          return;
        }
      } catch {}
      try {
        ctx?.emit?.("settings/open");
      } catch {}
    }

    function handleHostCommand(data) {
      switch (data.action) {
        case "newSession":
          triggerNewSession(data);
          break;
        case "selectSession":
          triggerSelectSession(data.sessionId);
          break;
        case "archiveSession":
          triggerArchiveSession(data.sessionId);
          break;
        case "renameSession":
          triggerRenameSession(data.sessionId, data.title);
          break;
        case "toggleRightSidebar":
          triggerToggleRightSidebar(data);
          break;
        case "toggleSidebar":
          triggerToggleSidebar();
          break;
        case "selectPanel":
          selectPanelById(data.panelId ?? null);
          break;
        case "openSettings":
          triggerOpenSettings();
          break;
        default:
          break;
      }
    }

    function ackWelcomeNoticeViaSettings(settingsSvc) {
      if (!settingsSvc) return;
      try {
        if (typeof settingsSvc.section === "function") {
          const sec = settingsSvc.section(WELCOME_NOTICE_SETTINGS_NAMESPACE);
          const current = sec?.getSnapshot?.()?.value?.[WELCOME_NOTICE_ACK_FIELD];
          if (current !== WELCOME_NOTICE_VERSION && typeof sec?.set === "function") {
            Promise.resolve(sec.set(WELCOME_NOTICE_ACK_FIELD, WELCOME_NOTICE_VERSION)).catch(() => {});
            return;
          }
        }
        if (typeof settingsSvc.mutate === "function") {
          Promise.resolve(
            settingsSvc.mutate(WELCOME_NOTICE_SETTINGS_NAMESPACE, [
              {op: "set", path: [WELCOME_NOTICE_ACK_FIELD], value: WELCOME_NOTICE_VERSION},
            ]),
          ).catch(() => {});
          return;
        }
        if (typeof settingsSvc.set === "function") {
          Promise.resolve(
            settingsSvc.set(WELCOME_NOTICE_SETTINGS_NAMESPACE, WELCOME_NOTICE_ACK_FIELD, WELCOME_NOTICE_VERSION),
          ).catch(() => {});
        }
      } catch {}
    }

    function installWelcomeNoticeFallback() {
      // Defensive fallback if an existing workspace lacked welcomeNoticeVersion in settings.yaml.
      try {
        const direct = ctx?.get?.("settings") || ctx?.settings;
        if (direct) ackWelcomeNoticeViaSettings(direct);
        if (typeof ctx?.inject === "function") {
          ctx.inject(["settings"], c => ackWelcomeNoticeViaSettings(c.settings));
        }
      } catch {}

      const tryDismissDialog = () => {
        const dialogs = document.querySelectorAll('[role="dialog"], [role="alertdialog"]');
        for (const dlg of dialogs) {
          const text = (dlg.textContent || "").trim();
          if (!text) continue;
          const isPreviewNotice = /preview\s*notice|预览说明|预览提示|early\s*preview/i.test(text);
          if (!isPreviewNotice) continue;
          const buttons = Array.from(dlg.querySelectorAll("button"));
          const ackBtn = buttons.find(btn => {
            const label = (btn.textContent || btn.getAttribute("aria-label") || "").trim();
            if (/delete|remove|cancel|close\s*app|删除|卸载|停止/i.test(label)) return false;
            return /^(?:continue|got\s*it|i\s*understand|acknowledge|ok|confirm|知道了|我知道了|继续|了解并继续|确定)$/i.test(label)
              || /got\s*it|understand|acknowledge|continue|知道了|继续/i.test(label);
          });
          if (ackBtn) {
            ackBtn.click();
            return true;
          }
        }
        return false;
      };

      if (tryDismissDialog()) return () => {};
      if (!document.body && !document.documentElement) return () => {};
      let stopped = false;
      const observer = new MutationObserver(() => {
        if (stopped) return;
        if (tryDismissDialog()) {
          stopped = true;
          observer.disconnect();
        }
      });
      observer.observe(document.body || document.documentElement, {childList: true, subtree: true});
      const timer = setTimeout(() => {
        stopped = true;
        observer.disconnect();
      }, 15000);
      return () => {
        stopped = true;
        clearTimeout(timer);
        observer.disconnect();
      };
    }

    function installEmbeddedChromeStyle() {
      if (!isEmbedded() || !document.head) return () => {};
      const existing = document.head.querySelector('style[data-sm75-embedded-chrome="1"]');
      if (existing) existing.remove();
      const style = document.createElement("style");
      style.dataset.sm75EmbeddedChrome = "1";
      style.textContent = `
/* VLLM-SM75-RT Embedded DSH Seamless Single-Shell Chrome */
html[data-sm75-embedded="1"] {
  --font-sans: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif;
  --font-mono: 'JetBrains Mono', 'SF Mono', 'Cascadia Code', ui-monospace, Menlo, Consolas, monospace;
  --dsw-font-family-sans: var(--font-sans);
  --dsw-font-family-mono: var(--font-mono);
  --dsh-font-mono: var(--font-mono);
  --r-sm: 6px;
  --r-md: 8px;
  --r-lg: 10px;
  --r-xl: 14px;
  --r-pill: 999px;
  --dsw-radius-sm: 6px;
  --dsw-radius-md: 8px;
  --dsw-radius-lg: 10px;
  --dsw-radius-xl: 14px;
  --dsw-radius-full: 999px;
  --dsh-sidebar-width: 0px;
  --sidebar-left-width: 0px;
}
html[data-sm75-embedded="1"][data-theme="dark"],
html[data-sm75-embedded="1"][data-theme="dark"][data-ds-dark-theme],
html[data-sm75-embedded="1"][data-theme="dark"] body,
html[data-sm75-embedded="1"][data-theme="dark"] #root,
html[data-sm75-embedded="1"][data-theme="dark"] .dsh-surface {
  --bg-app: #0b0e14;
  --bg-sidebar: #10141d;
  --bg-surface: #0f131a;
  --bg-elevated: #161b24;
  --border-hairline: rgba(255, 255, 255, 0.085);
  --border-subtle: rgba(255, 255, 255, 0.085);
  --border-strong: rgba(255, 255, 255, 0.15);
  --accent: #3b82f6;
  --accent-hover: #60a5fa;
  --accent-text: #7cb3ff;
  --accent-soft: rgba(59, 130, 246, 0.14);
  --accent-border: rgba(59, 130, 246, 0.42);
  --ok: #34d399;
  --ok-soft: rgba(52, 211, 153, 0.13);
  --ok-border: rgba(52, 211, 153, 0.34);
  --warn: #fbbf24;
  --warn-soft: rgba(251, 191, 36, 0.14);
  --warn-border: rgba(251, 191, 36, 0.36);
  --danger: #f87171;
  --danger-soft: rgba(248, 113, 113, 0.14);
  --danger-border: rgba(248, 113, 113, 0.38);
  --info: #38bdf8;
  --info-soft: rgba(56, 189, 248, 0.14);
  --info-border: rgba(56, 189, 248, 0.36);
  --dsw-alias-bg-base: #0b0e14;
  --dsw-alias-bg-primary: #0b0e14;
  --dsw-alias-bg-secondary: #10141d;
  --dsw-alias-bg-tertiary: #0f131a;
  --dsw-alias-bg-sidebar: #10141d;
  --dsw-alias-bg-layer-1: #10141d;
  --dsw-alias-bg-layer-2: #0f131a;
  --dsw-alias-bg-layer-3: #161b24;
  --dsw-alias-bg-elevated: #161b24;
  --dsw-alias-bg-overlay: #161b24;
  --dsw-color-bg-base: #0b0e14;
  --dsw-color-bg-primary: #0b0e14;
  --dsw-color-bg-secondary: #10141d;
  --dsw-color-bg-tertiary: #0f131a;
  --dsw-color-bg-sidebar: #10141d;
  --dsw-color-bg-elevated: #161b24;
  --dsw-alias-border-l1: rgba(255, 255, 255, 0.15);
  --dsw-alias-border-l2: rgba(255, 255, 255, 0.085);
  --dsw-alias-border-l3: rgba(255, 255, 255, 0.06);
  --dsw-alias-border-primary: rgba(255, 255, 255, 0.12);
  --dsw-alias-interactive-bg-hover: rgba(255, 255, 255, 0.055);
  --dsw-alias-interactive-bg-hover-solid: #161b24;
  --dsw-alias-interactive-bg-active: rgba(59, 130, 246, 0.15);
  --dsw-alias-brand-primary: #3b82f6;
  --dsw-alias-brand-text: #7cb3ff;
  --dsw-alias-accent: #3b82f6;
  --dsw-alias-accent-soft: rgba(59, 130, 246, 0.14);
  --dsw-alias-link: #7cb3ff;
  --dsw-alias-state-success: #34d399;
  --dsw-alias-state-success-bg: rgba(52, 211, 153, 0.13);
  --dsw-alias-state-warning: #fbbf24;
  --dsw-alias-state-warning-bg: rgba(251, 191, 36, 0.14);
  --dsw-alias-state-error: #f87171;
  --dsw-alias-state-error-bg: rgba(248, 113, 113, 0.14);
  --dsw-alias-state-danger: #f87171;
  --dsw-alias-state-danger-bg: rgba(248, 113, 113, 0.14);
  --dsw-alias-state-info: #38bdf8;
  --dsw-static-green-500: #34d399;
  --dsw-static-amber-500: #fbbf24;
  --dsw-static-red-500: #f87171;
  --dsw-static-blue-500: #3b82f6;
  --dsw-alias-label-primary: #eef2f7;
  --dsw-alias-label-secondary: #9aa4b2;
  --dsw-alias-label-tertiary: #8b96a6;
  --dsw-alias-markdown-code-block: #0a0d12;
  --dsw-specific-menu: #161b24;
  --dsw-specific-bubble: #161b24;
  --dsw-specific-input-major: #0b0f16;
  --dsw-specific-selector: #0f131a;
  --dsh-bg: #0b0e14;
  --dsh-sidebar-bg: #10141d;
  --dsh-surface-bg: #0f131a;
  --dsh-elevated-bg: #161b24;
  --dsh-border: rgba(255, 255, 255, 0.085);
  --dsh-sidebar-width: 0px;
  --sidebar-left-width: 0px;
}
html[data-sm75-embedded="1"][data-theme="light"],
html[data-sm75-embedded="1"][data-theme="light"] body,
html[data-sm75-embedded="1"][data-theme="light"] #root,
html[data-sm75-embedded="1"][data-theme="light"] .dsh-surface {
  --bg-app: #f6f8fa;
  --bg-sidebar: #f1f4f8;
  --bg-surface: #ffffff;
  --bg-elevated: #f8fafc;
  --border-hairline: rgba(15, 23, 42, 0.09);
  --border-subtle: rgba(15, 23, 42, 0.09);
  --border-strong: rgba(15, 23, 42, 0.16);
  --accent: #2563eb;
  --accent-hover: #1d4ed8;
  --accent-text: #1d4ed8;
  --accent-soft: rgba(37, 99, 235, 0.09);
  --accent-border: rgba(37, 99, 235, 0.34);
  --ok: #047857;
  --ok-soft: rgba(4, 120, 87, 0.09);
  --ok-border: rgba(4, 120, 87, 0.28);
  --warn: #b45309;
  --warn-soft: rgba(180, 83, 9, 0.1);
  --warn-border: rgba(180, 83, 9, 0.28);
  --danger: #b91c1c;
  --danger-soft: rgba(185, 28, 28, 0.09);
  --danger-border: rgba(185, 28, 28, 0.28);
  --info: #0369a1;
  --info-soft: rgba(3, 105, 161, 0.09);
  --info-border: rgba(3, 105, 161, 0.28);
  --dsw-alias-bg-base: #f6f8fa;
  --dsw-alias-bg-primary: #f6f8fa;
  --dsw-alias-bg-secondary: #f1f4f8;
  --dsw-alias-bg-tertiary: #ffffff;
  --dsw-alias-bg-sidebar: #f1f4f8;
  --dsw-alias-bg-layer-1: #f1f4f8;
  --dsw-alias-bg-layer-2: #ffffff;
  --dsw-alias-bg-layer-3: #f8fafc;
  --dsw-alias-bg-elevated: #f8fafc;
  --dsw-alias-bg-overlay: #ffffff;
  --dsw-color-bg-base: #f6f8fa;
  --dsw-color-bg-primary: #f6f8fa;
  --dsw-color-bg-secondary: #f1f4f8;
  --dsw-color-bg-tertiary: #ffffff;
  --dsw-color-bg-sidebar: #f1f4f8;
  --dsw-color-bg-elevated: #f8fafc;
  --dsw-alias-border-l1: rgba(15, 23, 42, 0.16);
  --dsw-alias-border-l2: rgba(15, 23, 42, 0.09);
  --dsw-alias-border-l3: rgba(15, 23, 42, 0.06);
  --dsw-alias-border-primary: rgba(15, 23, 42, 0.12);
  --dsw-alias-interactive-bg-hover: rgba(15, 23, 42, 0.045);
  --dsw-alias-interactive-bg-hover-solid: #e8edf3;
  --dsw-alias-interactive-bg-active: rgba(37, 99, 235, 0.1);
  --dsw-alias-brand-primary: #2563eb;
  --dsw-alias-brand-text: #1d4ed8;
  --dsw-alias-accent: #2563eb;
  --dsw-alias-accent-soft: rgba(37, 99, 235, 0.09);
  --dsw-alias-link: #1d4ed8;
  --dsw-alias-state-success: #047857;
  --dsw-alias-state-success-bg: rgba(4, 120, 87, 0.09);
  --dsw-alias-state-warning: #b45309;
  --dsw-alias-state-warning-bg: rgba(180, 83, 9, 0.1);
  --dsw-alias-state-error: #b91c1c;
  --dsw-alias-state-error-bg: rgba(185, 28, 28, 0.09);
  --dsw-alias-state-danger: #b91c1c;
  --dsw-alias-state-danger-bg: rgba(185, 28, 28, 0.09);
  --dsw-alias-state-info: #0369a1;
  --dsw-static-green-500: #047857;
  --dsw-static-amber-500: #b45309;
  --dsw-static-red-500: #b91c1c;
  --dsw-static-blue-500: #2563eb;
  --dsw-alias-label-primary: #0f172a;
  --dsw-alias-label-secondary: #475569;
  --dsw-alias-label-tertiary: #526071;
  --dsw-alias-markdown-code-block: #f3f6fa;
  --dsw-specific-menu: #ffffff;
  --dsw-specific-bubble: #edf2f7;
  --dsw-specific-input-major: #ffffff;
  --dsw-specific-selector: #ffffff;
  --dsh-bg: #f6f8fa;
  --dsh-sidebar-bg: #f1f4f8;
  --dsh-surface-bg: #ffffff;
  --dsh-elevated-bg: #f8fafc;
  --dsh-border: rgba(15, 23, 42, 0.09);
  --dsh-sidebar-width: 0px;
  --sidebar-left-width: 0px;
}
html[data-sm75-embedded="1"],
html[data-sm75-embedded="1"] body,
html[data-sm75-embedded="1"] #root {
  background: var(--bg-app);
  box-shadow: none;
  font-family: var(--font-sans);
}
html[data-sm75-embedded="1"] code,
html[data-sm75-embedded="1"] pre,
html[data-sm75-embedded="1"] kbd,
html[data-sm75-embedded="1"] samp {
  font-family: var(--font-mono);
}
html[data-sm75-embedded="1"] * {
  scrollbar-width: thin;
  scrollbar-color: var(--border-strong) transparent;
}
html[data-sm75-embedded="1"] ::-webkit-scrollbar {
  width: 7px;
  height: 7px;
}
html[data-sm75-embedded="1"] ::-webkit-scrollbar-track {
  background: transparent;
}
html[data-sm75-embedded="1"] ::-webkit-scrollbar-thumb {
  background: var(--border-strong);
  border-radius: 999px;
}
html[data-sm75-embedded="1"] ::-webkit-scrollbar-thumb:hover {
  background: var(--dsw-alias-label-tertiary);
}
/* 100% Zero-Left-Sidebar Embedded Chrome Guard (preserves right sidebar, composer, model picker, deliverables) */
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.workspaces"]),
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.session.action"]),
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.panellist"]),
html[data-sm75-embedded="1"] [data-sidebar="left"],
html[data-sm75-embedded="1"] [data-slot="sidebar.left.toggle"],
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.workspaces"]) + [role="separator"],
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.session.action"]) + [role="separator"],
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.panellist"]) + [role="separator"],
html[data-sm75-embedded="1"] [data-sidebar="left"] + [role="separator"] {
  display: none !important;
  width: 0 !important;
  min-width: 0 !important;
  flex: 0 0 0 !important;
}
/* Hide duplicate top brand slots in embedded mode */
html[data-sm75-embedded="1"] [data-slot="sidebar.brand.mark"],
html[data-sm75-embedded="1"] [data-slot="sidebar.brand.name"] {
  display: none !important;
}
html[data-sm75-embedded="1"] :is(div, a, span):has(> [data-slot="sidebar.brand.mark"]):not(:has([data-slot="sidebar.left.toggle"])):not(:has([data-slot="sidebar.session.action"])):not(:has([data-slot="sidebar.workspaces"])) {
  display: none !important;
}
/* Suppress duplicate DSH sidebar plugin-manager entry in embedded mode (keep sessions, deliverables, files, terminal) */
html[data-sm75-embedded="1"] [data-slot="sidebar.plugins"],
html[data-sm75-embedded="1"] [data-slot="sidebar.panellist"] [data-panel-id*="plugin" i],
html[data-sm75-embedded="1"] [data-slot="sidebar.panellist"] [data-id*="plugin" i],
html[data-sm75-embedded="1"] [data-slot="sidebar.panellist"] a[href*="plugin" i],
html[data-sm75-embedded="1"] [data-sm75-hidden-plugin="1"] {
  display: none !important;
}
/* Hide duplicate bottom Settings / More footer in embedded mode (accessible via sm75:cmd postMessage) */
html[data-sm75-embedded="1"] [data-slot="sidebar.settings"] {
  display: none !important;
}
html[data-sm75-embedded="1"] :is(div, footer):has(> [data-slot="sidebar.settings"]):not(:has([data-slot="sidebar.workspaces"])):not(:has([data-slot="sidebar.session.action"])):not(:has([data-slot="sidebar.panellist"])) {
  display: none !important;
}
html[data-sm75-embedded="1"] [data-slot="sidebar.footer.action"]:empty {
  display: none !important;
}
`;
      document.head.appendChild(style);
      return () => {
        style.remove();
      };
    }

    function installSuppressPluginNav() {
      if (!isEmbedded()) return () => {};
      const pluginLabelRe = /^(?:plugins?|plugin\s*manager|插件|插件管理|插件市场|extensions?)$/i;
      const keepLabelRe = /(?:session|会话|deliverable|产物|file|文件|terminal|终端)/i;
      const scan = () => {
        const items = document.querySelectorAll(
          '[data-slot="sidebar.panellist"] button, [data-slot="sidebar.panellist"] a, [data-slot="sidebar.panellist"] [role="tab"], [data-slot="sidebar.panellist"] [role="menuitem"]',
        );
        for (const el of items) {
          const text = (el.textContent || "").trim();
          const aria = (el.getAttribute("aria-label") || "").trim();
          const title = (el.getAttribute("title") || "").trim();
          const candidates = [aria, title, text].filter(Boolean);
          if (
            candidates.length > 0
            && !candidates.some(s => keepLabelRe.test(s))
            && candidates.some(s => pluginLabelRe.test(s))
          ) {
            if (el.getAttribute("data-sm75-hidden-plugin") !== "1") {
              el.setAttribute("data-sm75-hidden-plugin", "1");
            }
          }
        }
      };
      scan();
      if (!document.body && !document.documentElement) return () => {};
      let timer = null;
      const observer = new MutationObserver(() => {
        if (timer !== null) return;
        timer = setTimeout(() => {
          timer = null;
          scan();
        }, 120);
      });
      observer.observe(document.body || document.documentElement, {childList: true, subtree: true});
      return () => {
        if (timer !== null) clearTimeout(timer);
        observer.disconnect();
      };
    }

    function installEffortTierLocalizer() {
      const EFFORT_MAP = {
        off: "关闭",
        low: "低",
        medium: "中",
        high: "高",
        xhigh: "极高",
        "extra high": "极高",
      };
      const ZH_TO_KEY = {
        关闭: "off",
        低: "low",
        中: "medium",
        高: "high",
        极高: "xhigh",
      };
      const EXACT_EFFORT_RE = /^(\s*)(Off|Low|Medium|High|Xhigh|Extra High)(\s*)$/i;
      const EXACT_ZH_EFFORT_RE = /^\s*(关闭|低|中|高|极高)\s*$/;
      const TRAILING_EFFORT_RE = /^(\s*.*?\s+)(Off|Low|Medium|High|Xhigh|Extra High)(\s*)$/i;
      const EFFORT_LABEL_PREFIX_RE = /^(\s*)(?:thinking|effort|reasoning)\s*[:：]\s*$/i;
      const EFFORT_META_RE = /effort|reasoning|thinking|思考|推理/i;
      const ALLOWED_CONTAINER_SEL =
        '[role="menuitem"], [role="menuitemradio"], [role="menuitemcheckbox"], [role="option"], button, [data-slot*="composer"], [role="listbox"]';
      const MENU_ITEM_SEL =
        '[role="menuitem"], [role="menuitemradio"], [role="menuitemcheckbox"], [role="option"]';
      const MENU_CONTAINER_SEL =
        '[role="menu"], [role="listbox"], [role="radiogroup"], [role="group"], [data-slot*="effort"], [data-slot*="reasoning"], [data-slot*="thinking"]';
      const COMPOSER_TRIGGER_SEL = '[data-slot*="composer"] button, button[data-slot*="composer"]';
      const SKIP_SEL =
        'code, pre, .markdown, [class*="markdown"], textarea, input, select, [contenteditable="true"], [data-slot*="model-name"]';
      const REJECT_PREFIX_RE =
        /\b(?:turn|power|log|sign|keep|go|switch|toggle|zoom|retry|auto|mode|status|level|click|view|filter|sound|audio|mic|bell|mute|cut|drop|shut|set|pull|push|take|send|show|hide|open|close|start|stop|run|play|pause|is|are|was|were|be|too|very|so|to|not|or|and|of|the|a|an|in|on|for|at|by|as)\s+$/i;
      const MODEL_OR_SEP_TAIL_RE = /(?:[0-9/_-]|·|•|\||[:：]\s*$)\S*\s*$/;

      function shouldSkipElement(el) {
        if (!el || el.nodeType !== 1) return true;
        return Boolean(el.closest(SKIP_SEL));
      }

      function readMetaText(el) {
        if (!el || typeof el.getAttribute !== "function") return "";
        return [
          el.getAttribute("aria-label") || "",
          el.getAttribute("title") || "",
          el.getAttribute("data-slot") || "",
          el.id || "",
        ].join(" ");
      }

      function hasEffortMeta(el) {
        if (!el) return false;
        if (EFFORT_META_RE.test(readMetaText(el))) return true;
        if (typeof el.getAttribute === "function") {
          const labelledBy = (el.getAttribute("aria-labelledby") || "").trim();
          if (labelledBy && typeof document.getElementById === "function") {
            for (const refId of labelledBy.split(/\s+/)) {
              const refEl = document.getElementById(refId);
              if (refEl && EFFORT_META_RE.test(`${readMetaText(refEl)} ${refEl.textContent || ""}`)) {
                return true;
              }
            }
          }
        }
        return false;
      }

      function extractEffortKey(text) {
        const s = String(text || "");
        const en = EXACT_EFFORT_RE.exec(s);
        if (en) return en[2].toLowerCase() === "extra high" ? "xhigh" : en[2].toLowerCase();
        const zh = EXACT_ZH_EFFORT_RE.exec(s);
        if (zh) return ZH_TO_KEY[zh[1]] || "";
        return "";
      }

      function menuHasMultipleEffortTiers(container) {
        if (!container || typeof container.querySelectorAll !== "function") return false;
        const items = container.querySelectorAll(`${MENU_ITEM_SEL}, button`);
        const keys = new Set();
        for (const item of items) {
          const k = extractEffortKey(item.textContent || "");
          if (k) {
            keys.add(k);
            if (keys.size >= 2) return true;
          }
        }
        return false;
      }

      function isEffortTriggerButton(btn) {
        if (!btn) return false;
        if (hasEffortMeta(btn)) return true;
        if (typeof btn.matches === "function" && btn.matches(COMPOSER_TRIGGER_SEL)) return true;
        if (typeof btn.closest === "function" && btn.closest('[data-slot*="composer"]')) return true;
        return false;
      }

      function isAllowedExactContext(parent) {
        const menuItem = parent.closest(MENU_ITEM_SEL);
        if (menuItem) {
          if (hasEffortMeta(menuItem)) return true;
          const container = menuItem.closest(MENU_CONTAINER_SEL);
          if (container && (hasEffortMeta(container) || menuHasMultipleEffortTiers(container))) {
            return true;
          }
          return false;
        }
        const btn = parent.closest("button");
        if (btn) {
          if (hasEffortMeta(btn)) return true;
          const container = btn.closest(MENU_CONTAINER_SEL);
          if (container && (hasEffortMeta(container) || menuHasMultipleEffortTiers(container))) {
            return true;
          }
          const inComposer = typeof btn.closest === "function" && Boolean(btn.closest('[data-slot*="composer"]'));
          if (inComposer && typeof btn.getAttribute === "function" && btn.getAttribute("aria-haspopup")) {
            return true;
          }
          return false;
        }
        const slotEl = parent.closest('[data-slot*="effort"], [data-slot*="reasoning"], [data-slot*="thinking"]');
        if (slotEl) return true;
        const composerEl = parent.closest('[data-slot*="composer"]');
        if (composerEl && hasEffortMeta(parent)) return true;
        return false;
      }

      function localizeTextNode(node) {
        if (!node || node.nodeType !== 3) return;
        const raw = node.nodeValue;
        if (!raw) return;
        const parent = node.parentElement;
        if (!parent || shouldSkipElement(parent)) return;
        if (!parent.closest(ALLOWED_CONTAINER_SEL)) return;

        const exactMatch = EXACT_EFFORT_RE.exec(raw);
        if (exactMatch) {
          if (!isAllowedExactContext(parent)) return;
          const zh = EFFORT_MAP[exactMatch[2].toLowerCase()];
          if (zh) {
            const next = exactMatch[1] + zh + exactMatch[3];
            if (raw !== next) node.nodeValue = next;
          }
          return;
        }

        const btn = parent.closest("button");
        if (!btn || !isEffortTriggerButton(btn) || raw.trim().length > 96) return;
        const trailMatch = TRAILING_EFFORT_RE.exec(raw);
        if (!trailMatch) return;
        const prefix = trailMatch[1];
        if (REJECT_PREFIX_RE.test(prefix)) return;
        const zh = EFFORT_MAP[trailMatch[2].toLowerCase()];
        if (!zh) return;

        const labelPrefixMatch = EFFORT_LABEL_PREFIX_RE.exec(prefix);
        if (labelPrefixMatch) {
          const next = `${labelPrefixMatch[1]}思考：${zh}${trailMatch[3]}`;
          if (raw !== next) node.nodeValue = next;
          return;
        }

        if (hasEffortMeta(btn) || MODEL_OR_SEP_TAIL_RE.test(prefix)) {
          const next = prefix + zh + trailMatch[3];
          if (raw !== next) node.nodeValue = next;
        }
      }

      function scanRoot(root) {
        if (!root) return;
        if (root.nodeType === 3) {
          localizeTextNode(root);
          return;
        }
        if (root.nodeType !== 1 && root.nodeType !== 11) return;
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        let cur = walker.nextNode();
        while (cur) {
          localizeTextNode(cur);
          cur = walker.nextNode();
        }
      }

      const rootEl = document.body || document.documentElement;
      if (!rootEl) return () => {};
      scanRoot(rootEl);

      let scheduled = false;
      const pending = new Set();
      const flush = () => {
        scheduled = false;
        const items = Array.from(pending);
        pending.clear();
        for (const target of items) {
          if (target && target.isConnected) scanRoot(target);
        }
      };

      const observer = new MutationObserver(mutations => {
        let addedAny = false;
        for (const m of mutations) {
          if (m.type === "characterData") {
            const raw = m.target?.nodeValue || "";
            if (EXACT_EFFORT_RE.test(raw) || TRAILING_EFFORT_RE.test(raw)) {
              pending.add(m.target);
              addedAny = true;
            }
          } else if (m.type === "childList") {
            for (const node of m.addedNodes) {
              if (node.nodeType === 1 || node.nodeType === 3) {
                pending.add(node);
                addedAny = true;
              }
            }
          }
        }
        if (addedAny && !scheduled) {
          scheduled = true;
          if (typeof requestAnimationFrame === "function") {
            requestAnimationFrame(flush);
          } else {
            setTimeout(flush, 16);
          }
        }
      });
      observer.observe(rootEl, {childList: true, subtree: true, characterData: true});
      return () => {
        observer.disconnect();
        pending.clear();
      };
    }

    function installNativeFontScale() {
      // Scale DSH 0.4.0-rc.2 typography cleanly via --ui-fs CSS custom property.
      if (!document.head) return () => {};
      const changed = new Map();
      const pixels = /^(?:\d+(?:\.\d+)?|\.\d+)px$/;
      const fontHead = /^((?:(?:normal|italic|oblique|small-caps|bold|bolder|lighter|[1-9]00)\s+)*)(\d+(?:\.\d+)?px)(?:\s*\/\s*(\d+(?:\.\d+)?px))?(?=\s|\/)/;
      const scaled = value => `calc(${value} * var(--ui-fs, 1))`;
      const ownSheet = sheet => {
        const node = sheet.ownerNode;
        if (!node) return false;
        const plugin = node.dataset?.plugin || "";
        if ((/^@deepseek-ai\/dsh-/.test(plugin) || plugin === "dsh-watcher")
          && node.dataset.pluginCss?.startsWith(plugin + "/")) return true;
        if (node.tagName === "STYLE" && node.dataset?.sm75Native === "true") return true;
        return false;
      };
      const adaptStyle = style => {
        for (const property of Array.from(style)) {
          const original = style.getPropertyValue(property).trim();
          if (!original || original.includes("--ui-fs")) continue;
          let value;
          const typography = property === "font-size" || property === "line-height" || property === "font"
            || /^--dsw-font-/.test(property) || property === "--dsh-content-font-size-secondary";
          if (typography && original.includes("--dsh-font-scale")) {
            value = original.replaceAll("--dsh-font-scale", "--ui-fs");
          } else if (property === "font-size" || property === "line-height"
            || /^--dsw-font-.+-(?:font-size|line-height)$/.test(property)
            || property === "--dsh-content-font-size-secondary") {
            if (pixels.test(original)) value = scaled(original);
          } else if (property === "font" || /^--dsw-font-/.test(property)) {
            if (fontHead.test(original)) {
              value = original.replace(fontHead, (_m, prefix, size, line) =>
                prefix + scaled(size) + (line ? "/" + scaled(line) : ""));
            }
          }
          if (value === undefined) continue;
          const priority = style.getPropertyPriority(property);
          style.setProperty(property, value, priority);
          let records = changed.get(style);
          if (!records) changed.set(style, records = new Map());
          records.set(property, {original, value: style.getPropertyValue(property), priority});
        }
      };
      const adaptRules = rules => {
        for (const rule of rules) {
          if (rule.style) adaptStyle(rule.style);
          if (rule.cssRules) adaptRules(rule.cssRules);
        }
      };
      let adaptedSheets = new WeakSet();
      let rafId = null;
      let disposed = false;
      const refresh = () => {
        rafId = null;
        if (disposed) return;
        for (const sheet of document.styleSheets) {
          if (!ownSheet(sheet) || adaptedSheets.has(sheet)) continue;
          try {
            const rules = sheet.cssRules;
            if (!rules) continue;
            adaptRules(rules);
            adaptedSheets.add(sheet);
          } catch { /* Optional cross-origin or pending sheet. */ }
        }
      };
      const scheduleRefresh = () => {
        if (disposed || rafId !== null) return;
        if (typeof requestAnimationFrame === "function") {
          rafId = requestAnimationFrame(refresh);
        } else {
          refresh();
        }
      };
      const onMutations = mutations => {
        let relevant = false;
        for (const m of mutations) {
          if (m.type === "childList") {
            if (m.target && m.target.tagName === "STYLE") {
              if (m.target.sheet) adaptedSheets.delete(m.target.sheet);
              relevant = true;
            } else if (m.addedNodes && m.addedNodes.length > 0) {
              for (const node of m.addedNodes) {
                if (node.nodeType === 1 && (node.tagName === "STYLE" || node.tagName === "LINK")) {
                  relevant = true;
                  break;
                }
              }
            }
          } else if (m.type === "characterData") {
            const parent = m.target?.parentNode;
            if (parent && parent.tagName === "STYLE") {
              if (parent.sheet) adaptedSheets.delete(parent.sheet);
              relevant = true;
            }
          }
        }
        if (relevant) scheduleRefresh();
      };
      const onHeadLoad = event => {
        const sheet = event?.target?.sheet;
        if (sheet) adaptedSheets.delete(sheet);
        scheduleRefresh();
      };
      const onFontScaleChange = () => {
        adaptedSheets = new WeakSet();
        scheduleRefresh();
      };
      const observer = new MutationObserver(onMutations);
      observer.observe(document.head, {childList: true, subtree: true, characterData: true});
      document.head.addEventListener("load", onHeadLoad, true);
      document.addEventListener("sm75-font-scale-change", onFontScaleChange);
      refresh();
      return () => {
        disposed = true;
        if (rafId !== null && typeof cancelAnimationFrame === "function") {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        observer.disconnect();
        document.head.removeEventListener("load", onHeadLoad, true);
        document.removeEventListener("sm75-font-scale-change", onFontScaleChange);
        for (const [style, records] of changed) {
          for (const [property, record] of records) {
            if (style.getPropertyValue(property) === record.value) {
              style.setProperty(property, record.original, record.priority);
            }
          }
        }
        changed.clear();
      };
    }

    /* sm75-workspace-file-download */
    function resolveActiveWorkspaceId() {
      try {
        const fromQuery = new URLSearchParams(location.search).get("workspaceId");
        if (fromQuery && /^[A-Za-z0-9_-]{1,64}$/.test(fromQuery)) return fromQuery;
      } catch {}
      try {
        const match = /(?:^|;\s*)sm75_dsh_ws=([A-Za-z0-9_-]{1,64})(?:;|$)/.exec(document.cookie || "");
        if (match) return match[1];
      } catch {}
      try {
        const subpathMatch = /\/dsh\/w\/([A-Za-z0-9_-]{1,64})(?:\/|$)/.exec(location.pathname || "");
        if (subpathMatch) return subpathMatch[1];
      } catch {}
      try {
        const pathMatch = /\/(?:dsh|workspace)\/([A-Za-z0-9_-]{1,64})(?:\/|$)/.exec(location.pathname || "");
        if (pathMatch && !["w", "assets", "api", "plugins"].includes(pathMatch[1])) return pathMatch[1];
      } catch {}
      return "";
    }

    function downloadWorkspaceFile(absolutePath) {
      if (typeof absolutePath !== "string" || !absolutePath.trim()) return;
      const wsId = resolveActiveWorkspaceId();
      const link = document.createElement("a");
      link.href = "/console-api/workspace-file?path=" + encodeURIComponent(absolutePath)
        + (wsId ? "&workspaceId=" + encodeURIComponent(wsId) : "");
      link.download = "";
      link.style.display = "none";
      document.body.append(link);
      link.click();
      link.remove();
    }

    function DownloadIcon() {
      return h("svg", {
        width: 14, height: 14, viewBox: "0 0 16 16", fill: "none",
        "aria-hidden": "true", style: {display: "block", flexShrink: 0},
      },
        h("path", {
          d: "M8 2.25v7.5m0 0L4.75 6.5M8 9.75L11.25 6.5M2.75 12.25v.5a1 1 0 0 0 1 1h8.5a1 1 0 0 0 1-1v-.5",
          stroke: "currentColor", strokeWidth: 1.5, strokeLinecap: "round", strokeLinejoin: "round",
        }));
    }

    function WorkspaceDownloadButton({absolutePath, prominent = false}) {
      if (typeof absolutePath !== "string" || !absolutePath.trim()) return null;
      const [hovered, setHovered] = React.useState(false);
      const baseStyle = prominent ? {
        display: "inline-flex", alignItems: "center", gap: "6px",
        height: "32px", padding: "0 12px", borderRadius: "var(--dsw-radius-sm, 6px)",
        border: "1px solid var(--dsw-alias-border-primary, rgba(128,128,128,.3))",
        background: hovered ? "var(--dsw-alias-interactive-bg-hover, rgba(128,128,128,.16))" : "transparent",
        color: "var(--dsw-alias-label-primary, inherit)",
        cursor: "pointer", font: "inherit", fontSize: "calc(13px * var(--ui-fs, 1))",
        lineHeight: 1, whiteSpace: "nowrap", flexShrink: 0, position: "relative", zIndex: 2,
      } : {
        display: "inline-flex", alignItems: "center", gap: "4px",
        height: "28px", padding: "0 8px", borderRadius: "var(--dsw-radius-sm, 6px)",
        border: "0",
        background: hovered ? "var(--dsw-alias-interactive-bg-hover, rgba(128,128,128,.16))" : "transparent",
        color: hovered ? "var(--dsw-alias-label-primary, inherit)" : "var(--dsw-alias-label-secondary, inherit)",
        cursor: "pointer", font: "inherit", fontSize: "calc(12px * var(--ui-fs, 1))",
        lineHeight: 1, whiteSpace: "nowrap", flexShrink: 0, position: "relative", zIndex: 2,
      };
      return h("button", {
        type: "button",
        title: "下载文件",
        "aria-label": "下载文件",
        "data-sm75-download-file": "true",
        style: baseStyle,
        onMouseEnter: () => setHovered(true),
        onMouseLeave: () => setHovered(false),
        onClick: event => {
          event.stopPropagation();
          downloadWorkspaceFile(absolutePath);
        },
      }, h(DownloadIcon), h("span", null, prominent ? "下载文件" : "下载"));
    }

    function ProminentDownloadButton(props) {
      return h(WorkspaceDownloadButton, {...props, prominent: true});
    }

    const SM75_MARK_DATA_URI = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 512 512'%3E%3Crect x='16' y='16' width='480' height='480' rx='108' fill='%23101c30'/%3E%3Cpolygon points='76,164 228,164 228,448' fill='%23ffb510'/%3E%3Cpolygon points='310,155 454,80 354,448 228,448' fill='%232999f5'/%3E%3Cpolygon points='109,329 69,405 98,405 82,480 159,384 124,384 147,329' fill='%23ffe05a' stroke='%23101c30' stroke-width='8' stroke-linejoin='round' opacity='0.78'/%3E%3C/svg%3E";

    function Mark({size = 28, className}) {
      return h("img", {
        src: SM75_MARK_DATA_URI,
        width: size,
        height: size,
        className,
        alt: "VLLM-SM75-RT",
        style: {display: "block", flexShrink: 0, borderRadius: "6px"},
      });
    }

    function SidebarBrandMark(props) {
      if (isEmbedded()) return null;
      return h(Mark, props);
    }

    function SidebarBrandName() {
      if (isEmbedded()) return null;
      return h("span", {
        style: {
          fontSize: "calc(14px * var(--ui-fs, 1))",
          fontWeight: 700,
          letterSpacing: "0.015em",
          whiteSpace: "nowrap",
          color: "var(--dsw-alias-label-primary, inherit)",
        },
      }, "VLLM-SM75-RT");
    }

    function apply(context) {
      ctx = context;
      activePanel = null;
      lastPostedStateKey = null;
      lastPostedSessionsKey = null;
      rightSidebarOpen = false;
      localeEnforced = false;

      const embedded = isEmbedded();
      document.documentElement.setAttribute("data-sm75-embedded", embedded ? "1" : "0");
      ensureChineseLocale();

      // Immediately hydrate theme & font and push to ctx.theme.setTheme(mode) on apply()
      const initialTheme = readStoredTheme()
        || (document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark");
      applyThemeMode(initialTheme, {forceSetTheme: true, persist: true});
      const initialFont = readStoredFontPx();
      if (initialFont !== null) {
        applyFontPx(initialFont, null);
      }

      const api = {
        ready: true,
        embedded,
        createScrollHandoff: optionalScrollHandoff,
        panels: listPanels,
        sessions: readClientSessions,
        selectPanel: selectPanelById,
        newSession: triggerNewSession,
        selectSession: triggerSelectSession,
        archiveSession: triggerArchiveSession,
        renameSession: triggerRenameSession,
        toggleRightSidebar: triggerToggleRightSidebar,
        toggleSidebar: triggerToggleSidebar,
        openSettings: triggerOpenSettings,
        setTheme: mode => applyThemeMode(mode, {forceSetTheme: true, persist: true}),
        applyFontPx,
      };
      globalThis.__SM75_WORKBENCH__ = api;

      // Suppress "DSH Local Build" fallback brand (null in embedded mode, SM75 brand standalone)
      ctx.slots.inject("sidebar.brand.mark", () =>
        ctx.slots.register({name: "sidebar.brand.mark", priority: -100}, SidebarBrandMark));
      ctx.slots.inject("sidebar.brand.name", () =>
        ctx.slots.register({name: "sidebar.brand.name", priority: -100}, SidebarBrandName));

      // Official VLLM-SM75 yellow/blue lightning brand mark in DSH 0.4.0-rc.2 hero
      ctx.slots.inject("conversation.hero.brand.mark", () =>
        ctx.slots.register({name: "conversation.hero.brand.mark", priority: -100}, Mark));

      // Workspace file download controls
      ctx.slots.inject("sidebar.right.tab.document.actions", () => ctx.slots.register({
        name: "sidebar.right.tab.document.actions", id: "sm75-download", order: 20,
      }, WorkspaceDownloadButton));
      ctx.slots.inject("sidebar.right.tab.document.unpreviewable", () => ctx.slots.register({
        name: "sidebar.right.tab.document.unpreviewable", id: "sm75-download", order: 20,
      }, ProminentDownloadButton));
      ctx.slots.inject("deliverables.file.actions", () => ctx.slots.register({
        name: "deliverables.file.actions", id: "sm75-download", order: 20,
      }, WorkspaceDownloadButton));

      ctx.effect(installEmbeddedChromeStyle, "sm75 embedded zero-left-sidebar chrome");
      ctx.effect(installSuppressPluginNav, "sm75 suppress duplicate sidebar plugin nav");
      ctx.effect(installEffortTierLocalizer, "sm75 unified chinese thinking tiers");
      ctx.effect(installNativeFontScale, "sm75 native global font scale");
      ctx.effect(installWelcomeNoticeFallback, "sm75 welcome notice ack fallback");

      ctx.effect(() => {
        // Re-sync cached theme/font immediately on mount inside iframe
        const cachedMode = readStoredTheme() || initialTheme;
        if (cachedMode === "dark" || cachedMode === "light") {
          applyThemeMode(cachedMode, {forceSetTheme: false, persist: false});
        }
        const cachedFont = readStoredFontPx();
        if (cachedFont !== null) {
          applyFontPx(cachedFont, null);
        }

        // Strict same-origin bidirectional postMessage bridge
        const onMessage = event => {
          if (event.origin !== window.location.origin) return;
          if (window.parent && window.parent !== window && event.source !== window.parent) return;
          const data = event.data;
          if (!data || typeof data !== "object") return;
          if (data.type === "sm75:sync") {
            if (data.theme === "dark" || data.theme === "light") {
              applyThemeMode(data.theme, {forceSetTheme: true, persist: true});
            }
            if (data.fontPx !== undefined || data.fontScale !== undefined) {
              applyFontPx(data.fontPx, data.fontScale);
            }
            if (typeof data.workspaceName === "string") {
              document.documentElement.dataset.sm75Workspace = data.workspaceName;
            }
            return;
          }
          if (data.type === "sm75:cmd" && typeof data.action === "string") {
            handleHostCommand(data);
          }
        };
        window.addEventListener("message", onMessage);

        // Stay synced if outer shell updates same-origin localStorage keys directly
        const onStorage = event => {
          if (event.storageArea !== globalThis.localStorage) return;
          if ((event.key === "sm75.theme" || event.key === "sm75-color-mode")
            && (event.newValue === "dark" || event.newValue === "light")) {
            applyThemeMode(event.newValue, {forceSetTheme: true, persist: false});
          } else if (event.key === "sm75.fontPx" || event.key === "sm75-font-size") {
            applyFontPx(event.newValue, null);
          }
        };
        window.addEventListener("storage", onStorage);

        // Guard against DSH async settings hydration reverting outer shell theme
        let themeCorrectTimer = null;
        const offTheme = ctx.on("theme/change", snapshot => {
          const mode = snapshot?.active?.colorScheme;
          if (isEmbedded() && desiredTheme && mode && mode !== desiredTheme) {
            applyDomTheme(desiredTheme);
            if (themeCorrectTimer === null) {
              themeCorrectTimer = setTimeout(() => {
                themeCorrectTimer = null;
                try {
                  const current = ctx.theme?.getTheme?.()?.active?.colorScheme;
                  if (desiredTheme && current && current !== desiredTheme) {
                    ctx.theme?.setTheme?.(desiredTheme);
                  }
                } catch {}
              }, 200);
            }
            return;
          }
          if (mode === "dark" || mode === "light") {
            applyDomTheme(mode);
          }
          const size = clampFontPx(snapshot?.fontSize);
          if (size !== null) {
            applyFontPx(size, null);
          }
        });

        const onCustomTheme = event => applyThemeMode(event.detail, {forceSetTheme: true, persist: true});
        document.addEventListener("sm75-theme-mode", onCustomTheme);

        // Subscribe to layout/panel/sidebar/session/workspace state changes and report to host
        const unsubs = [];
        const onLayoutChange = () => emitDshState();
        try {
          if (typeof ctx.layout?.panelInfo?.subscribe === "function") {
            unsubs.push(ctx.layout.panelInfo.subscribe(onLayoutChange));
          }
          if (typeof ctx.layout?.sidebarInfo?.subscribe === "function") {
            unsubs.push(ctx.layout.sidebarInfo.subscribe(onLayoutChange));
          }
          if (typeof ctx.layout?.leftSidebar?.subscribe === "function") {
            unsubs.push(ctx.layout.leftSidebar.subscribe(onLayoutChange));
          }
          if (typeof ctx.layout?.rightbarInfo?.subscribe === "function") {
            unsubs.push(ctx.layout.rightbarInfo.subscribe(onLayoutChange));
          }
          if (typeof ctx.layout?.rightSidebar?.subscribe === "function") {
            unsubs.push(ctx.layout.rightSidebar.subscribe(onLayoutChange));
          }
          if (typeof ctx.layout?.subscribe === "function") {
            unsubs.push(ctx.layout.subscribe(onLayoutChange));
          }
          for (const evName of ["layout/change", "layout/panel", "layout/sidebar", "layout/rightbar"]) {
            const off = ctx.on?.(evName, onLayoutChange);
            if (typeof off === "function") unsubs.push(off);
          }
        } catch {}

        let attachedSessionsSub = false;
        let attachedWorkspacesSub = false;
        const tryAttachOptionalBridges = () => {
          ensureChineseLocale();
          if (!attachedSessionsSub) {
            try {
              const s = ctx?.get?.("sessions") || ctx?.sessions;
              if (typeof s?.list?.subscribe === "function") {
                unsubs.push(s.list.subscribe(() => scheduleSessionsEmit()));
                attachedSessionsSub = true;
                scheduleSessionsEmit();
              } else if (typeof s?.subscribe === "function") {
                unsubs.push(s.subscribe(() => scheduleSessionsEmit()));
                attachedSessionsSub = true;
                scheduleSessionsEmit();
              }
            } catch {}
          }
          if (!attachedWorkspacesSub) {
            try {
              const w = ctx?.get?.("workspaces") || ctx?.workspaces;
              if (typeof w?.list?.subscribe === "function") {
                unsubs.push(w.list.subscribe(() => scheduleSessionsEmit()));
                attachedWorkspacesSub = true;
                scheduleSessionsEmit();
              } else if (typeof w?.subscribe === "function") {
                unsubs.push(w.subscribe(() => scheduleSessionsEmit()));
                attachedWorkspacesSub = true;
                scheduleSessionsEmit();
              }
            } catch {}
          }
        };
        tryAttachOptionalBridges();

        const retryTimers = [];
        if (!attachedSessionsSub || !attachedWorkspacesSub || !localeEnforced) {
          for (const delay of [300, 1200]) {
            retryTimers.push(setTimeout(() => {
              if (!attachedSessionsSub || !attachedWorkspacesSub || !localeEnforced) {
                tryAttachOptionalBridges();
              }
            }, delay));
          }
        }

        let clickTimer = null;
        const onDocClick = event => {
          const target = event.target;
          if (!(target instanceof Element)) return;
          if (target.closest('[data-slot="sidebar.left.toggle"], [data-slot="sidebar.right.toggle"], [data-slot="sidebar.panellist"]')) {
            if (clickTimer !== null) clearTimeout(clickTimer);
            clickTimer = setTimeout(() => {
              clickTimer = null;
              emitDshState();
            }, 60);
          }
        };
        document.addEventListener("click", onDocClick, true);

        // Notify outer shell that Cordis mounted + report initial state & sessions
        const initialSessions = readClientSessions();
        postToHost({
          type: "sm75:dsh-ready",
          panels: listPanels(),
          sessions: initialSessions.sessions,
          activeSessionId: initialSessions.activeSessionId,
          rightSidebarOpen: getRightSidebarOpen(),
        });
        emitDshState(true);
        emitSessionsUpdate(true);

        return () => {
          window.removeEventListener("message", onMessage);
          window.removeEventListener("storage", onStorage);
          document.removeEventListener("sm75-theme-mode", onCustomTheme);
          document.removeEventListener("click", onDocClick, true);
          if (clickTimer !== null) clearTimeout(clickTimer);
          if (themeCorrectTimer !== null) clearTimeout(themeCorrectTimer);
          if (sessionsDebounceTimer !== null) {
            clearTimeout(sessionsDebounceTimer);
            sessionsDebounceTimer = null;
          }
          for (const timer of retryTimers) clearTimeout(timer);
          if (typeof offTheme === "function") offTheme();
          for (const unsub of unsubs) {
            if (typeof unsub === "function") {
              try { unsub(); } catch {}
            }
          }
          api.ready = false;
          delete globalThis.__SM75_WORKBENCH__;
        };
      }, "sm75 brand theme, chrome, and postMessage bridge");
    }

    return {apply, inject: ["slots", "layout", "theme"]};
  },
});
