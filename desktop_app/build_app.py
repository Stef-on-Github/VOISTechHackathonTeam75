import os
import subprocess
import shutil

# 1. CLEANUP PREVIOUS ARTIFACTS
for folder in ['build', 'dist', '__pycache__']:
    if os.path.exists(folder):
        shutil.rmtree(folder)
if os.path.exists("ASL_RealTime_Translator.spec"):
    os.remove("ASL_RealTime_Translator.spec")

# 2. CONFIGURATION
APP_NAME = "ASL_RealTime_Translator"
MAIN_SCRIPT = r"C:\Projects\MPII\slr_project01\02_new_20_words_1680\desktop_app\asl_desktop_app_ui_updated.py"  # Ensure this matches your final filename
MODEL_FILE = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras'
ACTIONS_FILE = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\actions_v2.pkl'

# 3. BUILD COMMAND
cmd = [
    "pyinstaller",
    "--noconsole",          # Hide the terminal window
    "--onefile",            # Single .exe file
    f"--name={APP_NAME}",
    
    # Asset Inclusion (Source;Dest)
    f"--add-data={MODEL_FILE};.",
    f"--add-data={ACTIONS_FILE};.",
    
    # Force collection of heavy AI libraries
    "--collect-all=tensorflow",
    "--collect-all=mediapipe",
    "--collect-all=keras",
    "--collect-all=pyttsx3",
    "--collect-all=ollama",
    
    # Hidden imports for Scikit-Learn (often missed by auto-analysis)
    "--hidden-import=sklearn.utils._typedefs",
    "--hidden-import=sklearn.utils._heap",
    "--hidden-import=sklearn.utils._sorting",
    "--hidden-import=sklearn.utils._vector_sentinel",
    
    # Exclude unused heavy UI libs to save space
    "--exclude-module=tkinter",
    "--exclude-module=matplotlib",
    
    "--clean",
    MAIN_SCRIPT
]

print(f"🚀 Building {APP_NAME}.exe... This will take a few minutes.")
subprocess.run(cmd)
print(f"✅ Build Complete! Your app is in the 'dist' folder.")