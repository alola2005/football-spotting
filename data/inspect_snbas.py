import json, os, sys

root = sys.argv[1]
jsons, videos = [], 0
for dirpath, dirs, files in os.walk(root):
    depth = dirpath[len(root):].count(os.sep)
    if depth <= 3:
        print(dirpath, "-", len(files), "files,", len(dirs), "folders")
    jsons += [os.path.join(dirpath, f) for f in files if f.endswith(".json")]
    videos += sum(f.endswith((".mkv", ".mp4")) for f in files)

print("JSON files:", len(jsons), " video files:", videos)

if jsons:
    with open(jsons[0], encoding="utf-8") as f:
        data = json.load(f)
    print("example file:", jsons[0])
    if isinstance(data, dict):
        print("top-level keys:", list(data.keys()))
        ann = data.get("annotations")
        if isinstance(ann, list) and ann:
            print("number of annotations:", len(ann))
            for a in ann[:5]:
                print(a)
            print("labels:", sorted({a.get("label") for a in ann}))