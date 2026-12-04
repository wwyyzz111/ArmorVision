# Windows PowerShell 输入 D:\CvLearning\RobotMaster\src\Camera\calibrate_run.ps1

$PY  = "D:\CvLearning\SourceCode\Anaconda\envs\yolo\python.exe"
$CAL = "D:\CvLearning\RobotMaster\src\Camera\calibrate.py"
$CFG = "D:\CvLearning\RobotMaster\src\Camera\distortionCoeffs_cameraMatrix_config.json"

$t0 = (Get-Item $CFG).LastWriteTime
& $PY $CAL @args
if ((Get-Item $CFG).LastWriteTime -gt $t0) {
    Write-Host "标定成功, 配置已更新: $CFG"
} else {
    Write-Host "标定失败, 配置无更新"
}
