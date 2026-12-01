Get-CimInstance Win32_Process -Filter "name='bash.exe'" |
  Where-Object { $_.CommandLine -match 'run_trackA' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Stop-Process -Id 34952 -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
"trackA killed"
