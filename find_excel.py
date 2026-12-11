import os

found = []
for root, dirs, files in os.walk("/storage/emulated/0/"):
    for f in files:
        if f.lower().endswith(('.xlsx', '.xls')):
            found.append(os.path.join(root, f))

print(f"Found {len(found)} Excel files:")
for p in found[:10]:
    print(p)
