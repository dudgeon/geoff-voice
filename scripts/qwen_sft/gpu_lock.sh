#!/bin/bash
# usage: gpu_lock.sh <command...>  -- holds /Users/geoff/repos/duo-voice/.gpu.lock while the command runs.
# Forwards SIGTERM/SIGINT to the command (sft_12hz.py then saves a checkpoint and exits) and always releases the lock.
L=/Users/geoff/repos/duo-voice/.gpu.lock
until mkdir "$L" 2>/dev/null; do sleep 10; done
trap 'rmdir "$L" 2>/dev/null' EXIT
"$@" &
pid=$!
trap 'kill -TERM $pid 2>/dev/null' TERM INT
wait $pid; rc=$?
wait $pid 2>/dev/null; rc=$?
exit $rc
