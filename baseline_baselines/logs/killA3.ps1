Get-CimInstance Win32_Process -Filter "name='bash.exe'" | Where-Object { $_.CommandLine -match 'run_trackA' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'run_baseline' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Start-Sleep -Seconds 3
"killed"
