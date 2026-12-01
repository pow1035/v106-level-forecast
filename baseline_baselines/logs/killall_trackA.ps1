# 杀所有 run_trackA bash 及其 python 子进程, 循环确认归零
for ($i = 0; $i -lt 5; $i++) {
  $b = Get-CimInstance Win32_Process -Filter "name='bash.exe'" | Where-Object { $_.CommandLine -match 'run_trackA' }
  if ($null -ne $b) { $b | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }
  $p = Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'run_baseline|final_phase' }
  if ($null -ne $p) { $p | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }
  Start-Sleep -Seconds 2
}
$b = (Get-CimInstance Win32_Process -Filter "name='bash.exe'" | Where-Object { $_.CommandLine -match 'run_trackA' } | Measure-Object).Count
$p = (Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'run_baseline' } | Measure-Object).Count
"trackA bash=$b python=$p"
