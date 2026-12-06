import os
import sys
from pathlib import Path

if __name__ == "__main__":
    home = Path(os.environ.get("USERPROFILE", str(Path.home())))
    # a windowed (no-console) build has no stdout/stderr: log to a file instead
    if sys.stdout is None or sys.stderr is None:
        log = home / "Documents" / "NaqshProjects" / "naqsh-gui.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        fh = open(log, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or fh
        sys.stderr = sys.stderr or fh
    from naqsh.cli import main
    args = sys.argv[1:] or ["gui", "--project", str(home / "Documents" / "NaqshProjects" / "default")]
    main(args)
