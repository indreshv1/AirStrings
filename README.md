# AirStrings
Real-time gesture-controlled virtual musical instrument

## Windows setup

1. Install 64-bit Python 3.13. The setup was tested with the [Python 3.13.17 Windows x64 installer](https://www.python.org/downloads/release/python-31317/).
2. Open PowerShell in the AirStrings repository. Run the first command with the path to your Python 3.13 executable. The path shown is the default for a per-user installation.

   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   ```

The commands use the project's virtual environment directly, so PowerShell activation is optional.
