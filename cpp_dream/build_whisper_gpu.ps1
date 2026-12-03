# Builds whisper_serve -> cpp_dream\build-gpu\ (see build_whisper_gpu.bat): auto, vulkan, cuda or cpu
param([string]$Gpu = "auto")
& "$PSScriptRoot\build_whisper_gpu.bat" $Gpu
exit $LASTEXITCODE
