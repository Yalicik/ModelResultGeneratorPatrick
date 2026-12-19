"""python -m realtest {edit|generate|sheet|compare|suite} ...   (run through scripts/py.sh; docs/REALTEST.md)"""
from __future__ import annotations

import sys

USAGE = __doc__ + """
    edit     [SCENE.yaml]                    top-view editor
    generate SCENE.yaml [SCENE.yaml ...]     simulated results bundle per scene (runs/real/<scene>/)
    sheet    SCENE.yaml [--out DIR]          set-up sheet only
    compare  runs/real/<scene> [--log CSV]   robot log vs the simulated run
    suite                                    index of scenes and results (runs/real/SUITE.md)
"""


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        return
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "edit":
        from .editor import main as m
    elif cmd == "generate":
        from .generate import main as m
    elif cmd == "sheet":
        from .sheet import main as m
    elif cmd == "compare":
        from .compare import main as m
    elif cmd == "suite":
        from .suite import main as m
    else:
        raise SystemExit(f"unknown command {cmd!r}\n{USAGE}")
    m(argv)


if __name__ == "__main__":
    main()
