@echo off
chcp 65001 > nul
echo Starting 11_BikeSharingDemand_REG on port 8511...
cd /d "C:\Users\Yusuf\Veri Bilimi Projeleri\Homework\KagglePro_v2\11_BikeSharingDemand_REG"
streamlit run streamlit_app.py --server.port=8511 --server.headless false
pause
