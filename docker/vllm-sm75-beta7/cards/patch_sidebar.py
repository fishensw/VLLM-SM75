#!/usr/bin/env python3
"""Bridge the SM75 sidebar owner to the rc.5 contextual workspace slot."""
import argparse
import hashlib
import os
from pathlib import Path
from subprocess import run

SIDEBAR = "/opt/harness/node_modules/@deepseek-ai/dsh-client-ui-sidebar/lib/client.js"
BRAND = "/opt/harness/node_modules/sm75-brand/lib/client.js"
SOURCE = "/opt/sm75-workbench/console/plugins/sm75-brand/lib/client.js"
BASE = {
    SIDEBAR: "a5c1aee4cffdfe8b887e84d867d46893e7da6f3bfa97271ca0b77550bb3c66db",
    BRAND: "91226578aab891bc2d11567a8132fe082a21e82f38b58a157414eb9e66c8de01",
}
MARK = "/* sm75-sidebar-section-context-v1 */"


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected sidebar hook anchor: {old}")
    return text.replace(old, new)


def patch(source, kind):
    if MARK in source:
        return source
    if hashlib.sha256(source.encode()).hexdigest() != BASE[kind]:
        raise ValueError(f"Unexpected {kind} input; check the installed DSH version")
    if kind == SIDEBAR:
        if 'function createScrollHandoff()' not in source:
            raise ValueError("Missing native scroll handoff")
        return change(source, 'return shell.sidebar(props, NativeSidebarRoot);',
                      MARK + '\n  return shell.sidebar({...props, sm75CreateScrollHandoff:createScrollHandoff}, NativeSidebarRoot);')
    source = change(source, 'function Sidebar({startSession, usePanels, renderSlot}) {',
                    MARK + '''
    function Sidebar({startSession, usePanels, renderSlot, sm75CreateScrollHandoff}) {
      const [handoff] = React.useState(sm75CreateScrollHandoff);
      const hookContext = React.useMemo(
        () => ({useSectionScroller: handoff.useSectionScroller}), [handoff]);
''')
    return change(source,
        'h("div",{className:"sm75-workspace-list"},renderSlot("sidebar.workspaces",{wide:true,expandSidebar:()=>{}}))',
        'h("div",{className:"sm75-workspace-list",ref:handoff.bindViewportRef,"data-sidebar-scrollport":""},'
        'renderSlot("sidebar.workspaces",{wide:true,expandSidebar:()=>{}},{hookContext}))')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/'))
    opts=parser.parse_args()
    updates={}
    for name in (SIDEBAR,BRAND,SOURCE):
        path=opts.root/name.lstrip('/')
        original=path.read_bytes().decode()
        updates[path]=patch(original, SIDEBAR if name==SIDEBAR else BRAND)
    for path, text in updates.items():
        run(['node','--check','--input-type=commonjs'],input=text.encode(),check=True)
    for path, text in updates.items():
        if path.read_bytes()!=text.encode():
            temp=path.with_name(path.name+'.sm75-next')
            temp.write_bytes(text.encode())
            temp.chmod(path.stat().st_mode & 0o777)
            os.replace(temp,path)
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path)


if __name__=='__main__':
    main()
