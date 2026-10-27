@echo off
REM SETLOCAL EnableDelayedExpansion

REM Define the array elements as a single string
SET arr_str=8 9 19 28 29 39 48 49 59 68 69 79 88 89 99 108 109 119 128 129 139 148 149 159 168 169 179

REM Source directory passed as the first argument
IF "%~1" == "" (
    ECHO Error: Missing source directory argument. Usage: script.bat [source_dir]
    EXIT /B 1
)

SET dir=%~1
REM SET "dir=..\%~1"
SET data_dir=cityscale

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
            REM python ./apls/convert.py "..\%data_dir%\20cities\region_%%i_graph_gt.pickle" "gt_%%i.json"
            python ./apls/convert.py "..\%dir%\graph\%%i.p" "..\%dir%\results\apls\prop_%%i.json"

            REM Navigate into apls directory, run go command, then navigate back
            PUSHD apls
            REM Quoting all arguments here too
            go run main.go "..\gt_%%i.json" "..\..\%dir%\results\apls\prop_%%i.json" "..\..\%dir%\results\apls\%%i.txt"
            POPD

        ) ELSE (
            ECHO File not found: "..\%dir%\graph\%%i.p"
        )

    )

)

REM Run the final Python script
python ./apls.py --dir %dir%

REM ENDLOCAL