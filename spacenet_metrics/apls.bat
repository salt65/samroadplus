@echo off

REM Define the key you want to extract and the JSON file path
SET "targetKey=test"
SET "jsonFile=../spacenet/data_split.json"


REM Use PowerShell to extract the array elements, one per line
:: Extract values and join them into a single variable using PowerShell
for /f "delims=" %%v in ('powershell -NoProfile -Command "(Get-Content %jsonFile% | ConvertFrom-Json).%targetKey% -join ' '"') do (
    set "arr_str=%%v"
)

REM Source directory passed as the first argument
IF "%~1" == "" (
    ECHO Error: Missing source directory argument. Usage: script.bat [source_dir]
    EXIT /B 1
)

SET dir=%~1
REM SET "dir=..\%~1"
SET data_dir=spacenet

REM Create the results directory
IF NOT EXIST "..\%dir%\results\apls" MKDIR "..\%dir%\results\apls"

ECHO Source directory set to: %dir%
ECHO Data directory set to: %data_dir%

SET skip=false
REM SET skip=true

REM Loop through the array elements
FOR %%i IN (%arr_str%) DO (
    REM Echo the path we are checking for debugging purposes
    REM ECHO Checking for file: "..\%dir%\graph\%%i.p"

    IF "%skip%"=="false" (

        REM Check if the file exists - the fix is in how %dir% is defined/used
        IF EXIST "..\%dir%\graph\%%i.p" (
            ECHO ========================%%i======================

            REM Execute Python scripts - all path arguments are now double-quoted for safety
            REM python ./apls/convert.py "..\%data_dir%\RGB_1.0_meter\%%i__gt_graph.p" "gt_%%i.json"
            python ./apls/convert.py "..\%dir%\graph\%%i.p" "..\%dir%\results\apls\prop_%%i.json"

            REM Navigate into apls directory, run go command, then navigate back
            PUSHD apls
            REM Quoting all arguments here too
            go run main.go "..\gt_%%i.json" "..\..\%dir%\results\apls\prop_%%i.json" "..\..\%dir%\results\apls\%%i.txt" "spacenet"
            POPD

        ) ELSE (
            ECHO File not found: "..\%dir%\graph\%%i.p"
        )

    )

)

REM Run the final Python script
python ./apls.py --dir %dir%