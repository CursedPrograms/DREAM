@echo off
REM ============================================================
REM  Builds whisper_serve.exe  ->  cpp_dream\build-gpu\
REM  Whisper on the GPU for the Python DREAMs (WhisperEngine in config.json), NVIDIA and AMD:
REM    build_whisper_gpu.bat           auto: Vulkan when the Vulkan SDK is installed, else CPU
REM    build_whisper_gpu.bat vulkan    any GPU: NVIDIA, AMD, Intel (needs the Vulkan SDK)
REM    build_whisper_gpu.bat cuda      NVIDIA only (needs the CUDA Toolkit)
REM    build_whisper_gpu.bat cpu
REM  Vulkan SDK: winget install --id KhronosGroup.VulkanSDK --interactive  (then a NEW terminal)
REM  Uses Visual Studio when it's there, else MinGW + Ninja (setup.bat). First build: several minutes.
REM ============================================================
cd /d "%~dp0"
set "GPU=%~1"
if "%GPU%"=="" set "GPU=auto"

where cmake >nul 2>&1 || (echo CMake is missing: run setup.bat, then open a NEW terminal. & exit /b 1)
where git   >nul 2>&1 || (echo Git is missing: run setup.bat, then open a NEW terminal. & exit /b 1)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "HAVE_VS="
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set "HAVE_VS=1"

if defined HAVE_VS (
    cmake -S . -B build-gpu -DDREAM_GPU=%GPU% || goto :fail
    cmake --build build-gpu --config Release --target whisper_serve -j || goto :fail
) else (
    where ninja >nul 2>&1 || (echo Ninja is missing: run setup.bat, then open a NEW terminal. & exit /b 1)
    cmake -S . -B build-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DDREAM_GPU=%GPU% || goto :fail
    cmake --build build-gpu --target whisper_serve -j || goto :fail
)

echo.
echo Built whisper_serve. Python DREAM uses it with WhisperEngine auto (no CUDA) or whispercpp.
echo Its model: download_weights.bat puts cpp_dream\models\ggml-^<WhisperModel^>.bin there.
exit /b 0

:fail
echo.
echo Build failed - see the messages above.
exit /b 1
