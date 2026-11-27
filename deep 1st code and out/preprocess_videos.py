# preprocess_videos.py
import argparse
import os
from utils import preprocess_videos_folder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='raw_videos', help='input root with train/val subfolders')
    parser.add_argument('--output', type=str, default='processed_faces', help='output image folder')
    parser.add_argument('--fps', type=int, default=1, help='frames per second to sample')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    preprocess_videos_folder(input_root=args.input, output_root=args.output, fps=args.fps)
    print("Preprocessing finished. Check", args.output)

if __name__ == "__main__":
    main()
