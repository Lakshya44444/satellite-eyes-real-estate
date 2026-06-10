import sys
import argparse
from data_fetcher import fetch_all_images


def main():
    parser = argparse.ArgumentParser(
        description="Multimodal Real Estate Valuation - Data Fetcher"
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        default="train.csv",
        help="Path to training data CSV/XLSX file"
    )

    args = parser.parse_args()
    fetch_all_images(args.data_path)


if __name__ == "__main__":
    main()
