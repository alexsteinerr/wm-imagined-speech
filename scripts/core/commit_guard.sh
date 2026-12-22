# Sourced by the queues. GPU memory used in WSL counts towards Windows' commit limit, and Windows kills the
# whole VM when it runs out. wait_commit NEED_GB pauses until enough is free (or returns if the query fails).
# Free = RAM + maximum page file size - committed, since the page file grows on demand.
commit_free_gb() {
  timeout 60 /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command '
    $o = Get-CimInstance Win32_OperatingSystem; $used = $o.TotalVirtualMemorySize - $o.FreeVirtualMemory
    $max = (Get-CimInstance Win32_PageFileSetting | Measure-Object MaximumSize -Sum).Sum
    if ($max -gt 0) { [int](($o.TotalVisibleMemorySize + $max*1KB - $used)/1MB) } else { [int]($o.FreeVirtualMemory/1MB) }' \
    2>/dev/null | tr -d '\r'
}
wait_commit() {   # ~34 for stage 1, ~26 for a fine-tune, ~10 for short GPU jobs
  local need=${1:-26} free logged=0
  while true; do
    free=$(commit_free_gb)
    [[ "$free" =~ ^[0-9]+$ ]] || return 0
    [ "$free" -ge "$need" ] && break
    if [ $logged = 0 ]; then
      echo "$(date '+%F %T') waiting for Windows memory: $free GB commit free, job needs $need ($0)" >> logs/wm/commands.log
      logged=1
    fi
    sleep 300
  done
  [ $logged = 1 ] && echo "$(date '+%F %T') Windows memory ok: $free GB commit free ($0)" >> logs/wm/commands.log
  return 0
}
