"""
data/download.py — download the tiny Shakespeare dataset.
Run once (requires internet):  python data/download.py
After that, training is fully offline.
"""

import urllib.request, os

URL  = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEST = os.path.join(os.path.dirname(__file__), "input.txt")


def download():
    if os.path.exists(DEST):
        size = os.path.getsize(DEST)
        print(f"Already downloaded: data/input.txt ({size:,} bytes)")
        return

    print(f"Downloading tiny Shakespeare from GitHub...")
    urllib.request.urlretrieve(URL, DEST)
    size = os.path.getsize(DEST)
    print(f"Saved to data/input.txt ({size:,} bytes)")
    print("\nTrain with:  python train.py --data data/input.txt")


if __name__ == "__main__":
    download()
