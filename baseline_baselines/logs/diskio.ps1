$c = Get-Counter '\Memory\Pages/sec','\Memory\Page Faults/sec' -SampleInterval 2 -MaxSamples 2
$c.CounterSamples | ForEach-Object { "{0} = {1:N0}" -f $_.Path, $_.CookedValue }
