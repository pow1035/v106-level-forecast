Get-CimInstance Win32_Process -Filter "name='bash.exe'" |
  Where-Object { $_.CommandLine -match 'run_cpu_ridge' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Get-CimInstance Win32_Process -Filter "name='python.exe'" |
  Where-Object { $_.CommandLine -match 'ridge' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
"ridge track killed"
