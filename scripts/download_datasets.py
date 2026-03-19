#!/usr/bin/env python3
import os
import argparse
import urllib.request
import tarfile
import zipfile
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    print(f"Downloading {url} to {output_path}...")
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
    print("Download complete.")

def extract_archive(archive_path, extract_dir):
    print(f"Extracting {archive_path} to {extract_dir}...")
    if archive_path.endswith("tar.gz") or archive_path.endswith("tgz"):
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=extract_dir)
    elif archive_path.endswith("zip"):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    else:
        print(f"Unsupported archive format for {archive_path}")
    print("Extraction complete.")

def download_openslr_indic(data_dir):
    """
    Downloads OpenSLR datasets for Hindi and Marathi.
    SLR63: Malayalam, SLR64: Marathi, SLR65: Bengali, SLR66: Hindi
    """
    # OpenSLR URLs
    slr_urls = {
        'hi': ('http://www.openslr.org/resources/66/hi_in_female.zip', 'hi_in_male.zip'),
        'mr': ('http://www.openslr.org/resources/64/mr_in_female.zip', 'mr_in_male.zip')
    }

    # Ensure base data dir exists
    slr_dir = os.path.join(data_dir, "openslr")
    os.makedirs(slr_dir, exist_ok=True)

    for lang, files in slr_urls.items():
        lang_dir = os.path.join(slr_dir, lang)
        os.makedirs(lang_dir, exist_ok=True)
        
        for file in files:
            # The files tuple already contains the full URL in this implementation
            # Just grab the filename for the output
            filename = file.split('/')[-1] if 'http' in file else file
            url = file if 'http' in file else f"http://www.openslr.org/resources/{'66' if lang=='hi' else '64'}/{file}"
            
            out_file = os.path.join(lang_dir, filename)
            
            if not os.path.exists(out_file):
                try:
                    download_url(url, out_file)
                    extract_archive(out_file, lang_dir)
                except Exception as e:
                    print(f"Failed to download {url}: {e}")
            else:
                print(f"{out_file} already exists. Skipping.")

def main():
    parser = argparse.ArgumentParser(description="Download Speech Datasets")
    parser.add_argument('--download_dir', type=str, default='../datasets/raw', help='Directory to store raw data')
    parser.add_argument('--dataset', type=str, choices=['openslr', 'all'], default='openslr', help='Dataset to download')
    
    args = parser.parse_args()
    os.makedirs(args.download_dir, exist_ok=True)

    if args.dataset in ['openslr', 'all']:
        download_openslr_indic(args.download_dir)
        
    print("\nNote: Mozilla Common Voice must be downloaded manually due to email gating/login requirements.")
    print("Visit https://commonvoice.mozilla.org/en/datasets to download Marathi, Hindi, and English datasets.")

if __name__ == "__main__":
    main()
