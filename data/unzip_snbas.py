import glob, os, zipfile

root = "data/snbas/SN-BAS-2024"
out = "data/snbas/extracted"
os.makedirs(out, exist_ok=True)

zips = glob.glob(f"{root}/*.zip")
print("zip files found:", len(zips))
for z in zips:
    print("extracting", z)
    with zipfile.ZipFile(z) as f:
        f.extractall(out)
print("done")