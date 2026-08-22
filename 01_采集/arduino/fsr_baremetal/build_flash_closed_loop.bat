@echo off
REM ============================================================
REM  ForceBand FSR 固件 v3 闭环版 编译 + 烧录 (ATmega328P / Nano)
REM  用法: build_flash_closed_loop.bat [COM口]   默认 COM5
REM ============================================================
setlocal
set PORT=%1
if "%PORT%"=="" set PORT=COM5

set TOOL=C:\Users\26052\.workbuddy\avr-toolchain\avr-gcc-16.1.0-x64-windows
set SKETCH=C:\Users\26052\Desktop\SeeMe\唯理腕带_ForceBand迁移工作流\01_采集\arduino\fsr_baremetal
cd /d "%SKETCH%"

echo [1/3] 编译 firmware_closed_loop.c ...
"%TOOL%\bin\avr-gcc.exe" -mmcu=atmega328p -DF_CPU=16000000UL -Os -Wall -o firmware_closed_loop.elf firmware_closed_loop.c
if errorlevel 1 ( echo 编译失败 & exit /b 1 )

echo [2/3] 生成 firmware_closed_loop.hex ...
"%TOOL%\bin\avr-objcopy.exe" -O ihex -R .eeprom firmware_closed_loop.elf firmware_closed_loop.hex
if errorlevel 1 ( echo hex 生成失败 & exit /b 1 )

echo [3/3] 烧录到 %PORT% ...
"%TOOL%\bin\avrdude.exe" -p atmega328p -c arduino -P %PORT% -b 115200 -U flash:w:firmware_closed_loop.hex:i
if errorlevel 1 (
  echo.
  echo 烧录失败。若提示 not in sync, 试 57600 波特率:
  echo   "%TOOL%\bin\avrdude.exe" -p atmega328p -c arduino -P %PORT% -b 57600 -U flash:w:firmware_closed_loop.hex:i
  exit /b 1
)
echo 烧录成功!
endlocal
