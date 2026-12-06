"""Start a .bat with no console (DETACHED_PROCESS), in its own process group, and outside the
caller's job object when allowed, so console Ctrl+C / job teardown cannot reach it."""
import subprocess, sys, os
DETACHED, NEWGRP, BREAKAWAY = 0x00000008, 0x00000200, 0x01000000
bat = os.path.abspath(sys.argv[1])
for flags in (DETACHED | NEWGRP | BREAKAWAY, DETACHED | NEWGRP):
    try:
        p = subprocess.Popen(["cmd.exe", "/c", bat], cwd=os.path.dirname(bat), creationflags=flags,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             close_fds=True)
        print(f"started {bat} pid={p.pid} flags={hex(flags)}"); break
    except OSError as e:
        print("retry without breakaway:", e)
