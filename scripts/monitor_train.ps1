# Samples RAM, C: free space and the training python process every N seconds.
# Usage: powershell -File scripts\monitor_train.ps1 -Out runs\panj_v3_monitor.csv -Seconds 30
param(
    [string]$Out = "runs\panj_v3_monitor.csv",
    [int]$Seconds = 30,
    [int]$Samples = 0          # 0 = run until stopped (Ctrl+C)
)
if (-not (Test-Path $Out)) { "time,free_ram_gb,c_free_gb,py_pids,py_ws_mb_total,py_peak_ws_mb" | Out-File -FilePath $Out -Encoding utf8 }
$n = 0
while ($true) {
    $os = Get-CimInstance Win32_OperatingSystem
    $free = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    $cfree = [math]::Round((Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'").FreeSpace / 1GB, 2)
    $py = Get-Process -Name python -ErrorAction SilentlyContinue
    if ($py) {
        $ids = ($py.Id -join ';')
        $ws = [math]::Round((($py | Measure-Object WorkingSet64 -Sum).Sum) / 1MB, 1)
        $peak = [math]::Round((($py | Measure-Object PeakWorkingSet64 -Sum).Sum) / 1MB, 1)
    } else { $ids = ''; $ws = 0; $peak = 0 }
    $line = "{0},{1},{2},{3},{4},{5}" -f (Get-Date -Format 's'), $free, $cfree, $ids, $ws, $peak
    Add-Content -Path $Out -Value $line -Encoding utf8
    $n++
    if ($Samples -gt 0 -and $n -ge $Samples) { break }
    Start-Sleep -Seconds $Seconds
}
