@echo off
cd /d "C:\Users\lutzp\NBA code"
echo ===== %date% %time% ===== >> auto_run_log.txt
git pull --no-edit >> auto_run_log.txt 2>&1
py main.py --upcoming >> auto_run_log.txt 2>&1
git add .
git commit -m "Auto picks %date%" >> auto_run_log.txt 2>&1
git push >> auto_run_log.txt 2>&1