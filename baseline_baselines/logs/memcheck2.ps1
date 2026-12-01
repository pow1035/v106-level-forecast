Get-CimInstance Win32_Process -Filter "name='python.exe'" | ForEach-Object {
  $p = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
  "{0}|WS={1:N0}MB|Private={2:N0}MB|PagedOut={3:N0}MB|CPU={4:N0}s|{5}" -f `
    $_.ProcessId, ($p.WorkingSet64/1MB), ($p.PrivateMemorySize64/1MB), ($p.PagedMemorySize64/1MB), ($_.UserModeTime/10000000), ($_.CommandLine -replace '.*run_baseline','run_baseline')
}
