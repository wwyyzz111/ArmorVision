# Windows PowerShell 输入 D:\CvLearning\RobotMaster\src\BMI088\calibrate_run.ps1

$PY   = "D:\CvLearning\SourceCode\Anaconda\envs\yolo\python.exe"
$CAL  = "D:\CvLearning\RobotMaster\src\BMI088\calibrate.py"
$BIN  = "D:\CvLearning\RobotMaster\src\BMI088\capture.bin"
$CFG  = "D:\CvLearning\RobotMaster\src\BMI088\R_ref2vehicle_config.json"
$PORT = "COM3"
$SEC  = 5

$sp = [System.IO.Ports.SerialPort]::new($PORT, 460800, 'None', 8, 'One')
$sp.Open(); $sp.DtrEnable = $false; $sp.RtsEnable = $false
Start-Sleep -Milliseconds 400; $sp.DiscardInBuffer()

$fs = [System.IO.File]::Create($BIN)
$sw = [System.Diagnostics.Stopwatch]::StartNew()
while ($sw.Elapsed.TotalSeconds -lt $SEC) {
    $n = $sp.BytesToRead
    if ($n -gt 0) { $b = New-Object byte[] $n; $sp.Read($b,0,$n) | Out-Null; $fs.Write($b,0,$n) }
    else { Start-Sleep -Milliseconds 5 }
}
$fs.Close(); $sp.Close()

$t0 = (Get-Item $CFG).LastWriteTime
& $PY $CAL $BIN
if ((Get-Item $CFG).LastWriteTime -gt $t0) {
    Write-Host "标定成功, 配置已更新: $CFG"
} else {
    Write-Host "标定失败, 配置无更新"
}
