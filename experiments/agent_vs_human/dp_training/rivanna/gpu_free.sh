#!/bin/bash
# Free GPUs per partition and type; "usable" counts only nodes that also have >= MINCPU idle cores
# and >= MINMEM GB free memory.   MINCPU=4 MINMEM=24 bash gpu_free.sh [partition ...]
MINCPU=${MINCPU:-8}
MINMEM=${MINMEM:-32}
PARTS=${*:-gpu interactive gpu-mig}
for P in $PARTS; do
    sinfo -p "$P" -N -h -O 'NodeList:25,Gres:40,GresUsed:50,CPUsState:20,AllocMem:12,Memory:12,StateCompact:10' |
    awk -v part="$P" -v mincpu="$MINCPU" -v minmem="$MINMEM" '
    {
        split($2, g, ":"); type = g[2]; total = g[3]; sub(/\(.*/, "", total)
        split($3, u, ":"); used = u[3]; sub(/\(.*/, "", used)
        split($4, c, "/"); idle = c[2]
        freemem = ($6 - $5) / 1024
        state = $7
        if (type == "" || state ~ /down|drain|maint|resv/) next
        free = total - used
        nodes[type]++; gpus[type] += total; freeg[type] += free
        if (free > 0 && idle >= mincpu && freemem >= minmem) usable[type] += free
    }
    END {
        for (t in nodes) printf "%-12s %-14s nodes %3d  gpus %4d  free %3d  usable %3d\n", part, t, nodes[t], gpus[t], freeg[t], usable[t]
    }'
done
echo "pending GPU jobs per partition:"
squeue -t PD -h -o '%P %b' | grep -i gpu | awk '{print $1}' | sort | uniq -c
