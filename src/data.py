"""Read and upload CSV files using the standard AWS credential chain."""
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd


def parse_s3_uri(uri):
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError("Expected s3://bucket/path/to/file.csv")
    return parsed.netloc, parsed.path.lstrip("/")


def load_data(source):
    if source.startswith("s3://"):
        import boto3
        bucket, key = parse_s3_uri(source)
        response = boto3.client("s3").get_object(Bucket=bucket, Key=key)
        with response["Body"] as body:
            return pd.read_csv(body)
    return pd.read_csv(Path(source))


def upload_data(local_file, uri):
    import boto3
    bucket, key = parse_s3_uri(uri)
    client = boto3.client("s3")
    client.upload_file(str(local_file), bucket, key,
                       ExtraArgs={"ContentType": "text/csv"})
    result = client.head_object(Bucket=bucket, Key=key)
    if result["ContentLength"] != Path(local_file).stat().st_size:
        raise RuntimeError("Uploaded object size differs from local file")
    print(f"Verified {result['ContentLength']:,} bytes at {uri}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Upload raw Airbnb file to S3")
    parser.add_argument("--local-file", required=True)
    parser.add_argument("--s3-uri", required=True)
    args = parser.parse_args()
    upload_data(args.local_file, args.s3_uri)
