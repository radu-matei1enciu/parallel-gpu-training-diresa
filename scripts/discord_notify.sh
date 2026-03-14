#!/bin/bash
WEBHOOK="https://discord.com/api/webhooks/1482242788543434783/vt6GyRSusSN3GaVI9vtwyVrKTswc-yLGN25qx13f2O7SQQvWwj2uzD5Hjc_CUurps5tP"
INTERVAL=60
declare -A OLD_ETA
declare -A SEEN_JOBS

# Startup
json_startup="{\"content\":\"✅ ETA Watcher started - $(date)\"}"
curl -s -X POST -H "Content-Type: application/json" -d "$json_startup" "$WEBHOOK" > /dev/null

while true; do
  JOBS=$(mysqueue | awk '$1 ~ /^[0-9]/ && $5 == "PENDING" {print $1}')
  for JOB in $JOBS; do
    # New job ping
    if [[ -z "${SEEN_JOBS[$JOB]}" ]]; then
      JOBNAME=$(squeue -j "$JOB" --format="%j" --noheader 2>/dev/null || echo "Unknown")
      json_new="{\"content\":\"➕ **New job queued**: $JOBNAME ($JOB)\"}"
      curl -s -X POST -H "Content-Type: application/json" -d "$json_new" "$WEBHOOK" > /dev/null
      SEEN_JOBS[$JOB]=1
    fi

    NEW_ETA=$(squeue -j "$JOB" --format="%20S" --noheader 2>/dev/null || echo "Gone")
    if [[ -n "${OLD_ETA[$JOB]}" && "$NEW_ETA" != "${OLD_ETA[$JOB]}" ]]; then
      JOBNAME=$(squeue -j "$JOB" --format="%j" --noheader 2>/dev/null || echo "Unknown")
      json_data="{\"content\":\"🚨 **$JOBNAME** ($JOB) ETA: **${OLD_ETA[$JOB]} → $NEW_ETA**\"}"
      curl -s -X POST -H "Content-Type: application/json" -d "$json_data" "$WEBHOOK" > /dev/null
    fi
    OLD_ETA[$JOB]="$NEW_ETA"
  done
  sleep $INTERVAL
done

