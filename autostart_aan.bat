@echo off
rem Muziekjes automatisch starten als je inlogt op de pc (geminimaliseerd venster).
powershell -NoProfile -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Startup') + '\Muziekjes.lnk'); $s.TargetPath = '%~dp0start.bat'; $s.WorkingDirectory = '%~dp0'; $s.WindowStyle = 7; $s.Save()"
echo.
echo Klaar: Muziekjes start nu vanzelf als je de pc aanzet en inlogt.
echo Uitzetten: dubbelklik autostart_uit.bat
pause
