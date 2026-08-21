import os

train_file = "dataset_custom/valid.csv"
valid_file = "dataset_custom/train.csv"

with open(train_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

laufey_lines = []
remaining_lines = []

for line in lines:
    parts = line.strip().split("|")

    if len(parts) >= 3 and parts[2] == "Charles_Wesley_Godwin":
        laufey_lines.append(line)
    else:
        remaining_lines.append(line)

# Ghi lại train.csv
with open(train_file, "w", encoding="utf-8") as f:
    f.writelines(remaining_lines)

# Ghi thêm vào valid.csv
with open(valid_file, "a", encoding="utf-8") as f:
    f.writelines(laufey_lines)

print(f"Đã chuyển {len(laufey_lines)} dòng Charles_Wesley_Godwin sang train.csv")
print(f"Còn lại {len(remaining_lines)} dòng trong valid.csv")