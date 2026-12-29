#!/bin/bash
# as_service.sh CMD..: with the right to raise its own priority, as the unit gives it
exec sudo -n --preserve-env setpriv --reuid=agent --regid=agent --init-groups --inh-caps=+sys_nice --ambient-caps=+sys_nice env HOME=/home/agent PATH="$PATH" ${NVL:+LD_LIBRARY_PATH=$NVL} "$@"
