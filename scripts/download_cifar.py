import os
import urllib.request

url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
target_path = "data/cifar-10-python.tar.gz"
os.makedirs("data", exist_ok=True)

print(f"Downloading {url} to {target_path}...")
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})

with urllib.request.urlopen(req) as response, open(target_path, 'wb') as out_file:
    chunk_size = 1024 * 1024
    downloaded = 0
    total_size = int(response.headers.get('Content-Length', 0))
    while True:
        chunk = response.read(chunk_size)
        if not chunk:
            break
        out_file.write(chunk)
        downloaded += len(chunk)
        if total_size > 0:
            print(f"Progress: {downloaded / (1024*1024):.1f} / {total_size / (1024*1024):.1f} MB ({100.0 * downloaded / total_size:.1f}%)", flush=True)

print("[SUCCESS] Download complete!")
