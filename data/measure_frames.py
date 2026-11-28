import os

root = "data/frames"
total = 0
for dirpath, dirs, files in os.walk(root):
    jpgs = [f for f in files if f.endswith(".jpg")]
    if jpgs:
        size = sum(os.path.getsize(os.path.join(dirpath, f)) for f in jpgs)
        total += size
        print(f"{dirpath}: {len(jpgs)} frames, {size/1e9:.2f} GB")
print(f"TOTAL: {total/1e9:.2f} GB")