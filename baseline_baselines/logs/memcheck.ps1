$os = Get-CimInstance Win32_OperatingSystem
"RAM total {0:N1} GB, free {1:N1} GB, commit used {2:N1} GB of {3:N1} GB" -f `
  ($os.TotalVisibleMemorySize/1MB), ($os.FreePhysicalMemory/1MB), `
  (($os.TotalVirtualMemorySize-$os.FreeVirtualMemory)/1MB), ($os.TotalVirtualMemorySize/1MB)
$top = Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 8
$top | ForEach-Object { "{0,-24} {1,8:N0} MB" -f $_.ProcessName, ($_.WorkingSet64/1MB) }
