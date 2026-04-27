import json

file_path = "/home/student/hoa/server_backup/utils/Data/val_vae.json"

# Kiểm tra nội dung file
with open(file_path,"r") as file:
    data = json.load(file)