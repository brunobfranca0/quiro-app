@echo off
rem Quiro - instala na primeira execucao e abre o programa.
rem Argumentos extras sao repassados, por exemplo: rodar.bat --keys
cd /d "%~dp0"

if exist ".venv\instalado-3.ok" goto rodar

echo.
echo Preparando o Quiro - so na primeira vez, leva alguns minutos...
echo.
where py >nul 2>nul
if errorlevel 1 goto sem_python
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 goto sem_python

if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 goto erro
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto erro
echo ok > ".venv\instalado-3.ok"

:rodar
".venv\Scripts\python.exe" -m quiro --fullscreen %*
if errorlevel 1 pause
exit /b 0

:sem_python
echo Python 3.12 nao foi encontrado.
echo Instale pelo site python.org - versao 3.12 - e rode este arquivo de novo.
pause
exit /b 1

:erro
echo.
echo A instalacao falhou. Confira a conexao com a internet e rode este arquivo de novo.
pause
exit /b 1
