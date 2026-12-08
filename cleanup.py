import shutil
import os

start_dir = "/home/dti/Documents/VLA/vla_data/pickle"

# for each folder in start_dir, check if it contains a folder name "combined_frames", if it does, delete the folder "combined_frames"
for folder in sorted(os.listdir(start_dir)):
    folder_path = os.path.join(start_dir, folder)
    if os.path.isdir(folder_path):
        combined_frames_path = os.path.join(folder_path, "combined_frames")
        if os.path.exists(combined_frames_path):
            print(f"Deleting {combined_frames_path}")
            shutil.rmtree(combined_frames_path)