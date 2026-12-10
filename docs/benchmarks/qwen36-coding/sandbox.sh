#!/bin/bash
# Runs runner.py on one solution inside a sandbox of WSL (Ubuntu 22.04, as root, which only sets the sandbox up):
#   - its own network namespace: no network at all (not even loopback is up);
#   - its own mount namespace: every Windows drive and WSL mount under /mnt is unmounted, so no Windows file and no Windows program is reachable;
#   - /tmp, /var/tmp and /dev/shm are fresh in-memory folders mounted noexec, nosuid, nodev: nothing the code writes can be executed
#     (this also keeps WSL's way of starting Windows programs from a Linux file out of reach);
#   - its own process namespace; the code runs as the user nobody with no new privileges, at most 2 GiB of address space, files of 16 MiB, 64 processes,
#     and is killed after SECONDS (plus 2).
# Usage (from Windows): wsl -d Ubuntu-22.04 -u root -- bash sandbox.sh SRC_DIR SECONDS
#   SRC_DIR holds runner.py, task.py and solution.py (a /mnt/... path is fine: the files are copied in before the drives are unmounted).
set -eu
SRC=$1
LIMIT=$2
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "SECONDS must be a number" >&2; exit 2; }
exec unshare --net --mount --pid --fork --mount-proc --propagation private /bin/bash -s "$SRC" "$LIMIT" <<'INSIDE'
set -eu
SRC=$1
LIMIT=$2
for d in /tmp /var/tmp /dev/shm; do mount -t tmpfs -o noexec,nosuid,nodev,size=64m,mode=1777 tmpfs "$d"; done
mkdir /tmp/w
cp "$SRC/runner.py" "$SRC/task.py" "$SRC/solution.py" /tmp/w/
chown -R 65534:65534 /tmp/w
# unmount everything under /mnt, deepest first
awk '$2 ~ /^\/mnt\// {print $2}' /proc/mounts | sort -r | while read -r m; do umount -l "$m" 2>/dev/null || true; done
if awk '$2 ~ /^\/mnt\/[a-z]$/' /proc/mounts | grep -q .; then echo "a Windows drive is still mounted" >&2; exit 3; fi
cd /tmp/w
exec prlimit --as=2147483648 --fsize=16777216 --nproc=64 --nofile=256 -- \
  setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs -- \
  timeout -k 2 "$LIMIT" /usr/bin/python3 -I /tmp/w/runner.py /tmp/w/task.py /tmp/w/solution.py "$LIMIT"
INSIDE
