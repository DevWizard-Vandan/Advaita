import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
OUT_FILE = "data/cifar-10-python.tar.gz"
NUM_THREADS = 16
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

def download_chunk(start, end, part_num):
    req = urllib.request.Request(URL, headers=HEADERS)
    req.add_header('Range', f'bytes={start}-{end}')
    with urllib.request.urlopen(req) as resp:
        return part_num, resp.read()

def fast_download():
    os.makedirs("data", exist_ok=True)
    req = urllib.request.Request(URL, headers=HEADERS, method='HEAD')
    with urllib.request.urlopen(req) as resp:
        total_size = int(resp.headers.get('Content-Length', 0))

    print(f"Total size: {total_size / (1024*1024):.2f} MB. Downloading with {NUM_THREADS} parallel threads...", flush=True)
    chunk_size = total_size // NUM_THREADS
    ranges = []
    for i in range(NUM_THREADS):
        start = i * chunk_size
        end = (start + chunk_size - 1) if i < NUM_THREADS - 1 else total_size - 1
        ranges.append((start, end, i))

    parts = [None] * NUM_THREADS
    completed = 0
    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = [executor.submit(download_chunk, s, e, idx) for s, e, idx in ranges]
        for f in futures:
            idx, data = f.result()
            parts[idx] = data
            completed += 1
            print(f"Downloaded chunk {completed}/{NUM_THREADS} ({len(data)/(1024*1024):.2f} MB)", flush=True)

    with open(OUT_FILE, 'wb') as f_out:
        for p in parts:
            f_out.write(p)
    print(f"[SUCCESS] Downloaded {OUT_FILE} cleanly.", flush=True)

if __name__ == "__main__":
    fast_download()
