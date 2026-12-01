import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config

OUTPUT_NAMES = ("combined_data.json", "aggregate_metrics.json")


def _positive_int_env(name):
    raw = os.environ[name]
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None
    if value < 1:
        raise ValueError(f"{name}={value} must be at least 1")
    return value


def fetch_settings():
    threads = _positive_int_env("SUMMARIZER_FETCH_THREADS")
    pool = _positive_int_env("SUMMARIZER_MAX_POOL_CONNECTIONS")
    if pool < threads:
        raise ValueError(
            f"SUMMARIZER_MAX_POOL_CONNECTIONS={pool} is smaller than SUMMARIZER_FETCH_THREADS={threads}"
        )
    return threads, pool


def _is_worker_result(key):
    return key.endswith(".json") and key.rsplit("/", 1)[-1] not in OUTPUT_NAMES


def _fetch(s3_client, bucket_name, key):
    return s3_client.get_object(Bucket=bucket_name, Key=key)["Body"].read()


def lambda_handler(event, context):
    t_aggregate_start = time.time()
    threads, pool = fetch_settings()

    s3_client = boto3.client("s3", config=Config(max_pool_connections=pool))

    payload_bucket = event["body"]["S3_BUCKET"]
    payload_key = event["body"]["S3_KEY"]
    obj = s3_client.get_object(Bucket=payload_bucket, Key=payload_key)
    payload_data = json.loads(obj["Body"].read().decode("utf-8"))

    prefix = payload_data[0]["RESULT_PATH"].rstrip("/")
    bucket_name = payload_data[0]["DATA_BUCKET"]
    output_prefix = event["body"].get("OUTPUT_PREFIX", prefix).rstrip("/")

    logging.info(f"Combined result will be saved in {output_prefix}")

    t_list_start = time.time()
    paginator = s3_client.get_paginator("list_objects_v2")
    contents = []
    for page in paginator.paginate(Bucket=bucket_name, Prefix=f"{prefix}/"):
        contents.extend(page.get("Contents", []))
    list_s = time.time() - t_list_start

    if not contents:
        return {
            "statusCode": 404,
            "body": json.dumps("Output/No files found in the specified S3 bucket or prefix.")
        }

    output_file_key = f"{output_prefix}/combined_data.json"
    metrics_file_key = f"{output_prefix}/aggregate_metrics.json"
    keys = [item["Key"] for item in contents if _is_worker_result(item["Key"])]

    t_fetch_start = time.time()
    if threads == 1:
        bodies = [_fetch(s3_client, bucket_name, key) for key in keys]
    else:
        with ThreadPoolExecutor(max_workers=threads) as executor:
            bodies = list(executor.map(lambda key: _fetch(s3_client, bucket_name, key), keys))
    fetch_s = time.time() - t_fetch_start

    all_data = []
    ranks_aggregated = 0
    bytes_aggregated = 0
    for file_key, body_bytes in zip(keys, bodies):
        bytes_aggregated += len(body_bytes)
        try:
            data = json.loads(body_bytes.decode("utf-8"))
        except json.JSONDecodeError:
            return {
                "statusCode": 500,
                "body": json.dumps(f"Error decoding JSON in file {file_key}")
            }
        if isinstance(data, list):
            all_data.extend(data)
        else:
            all_data.append(data)
        ranks_aggregated += 1

    s3_client.put_object(
        Bucket=bucket_name,
        Key=output_file_key,
        Body=json.dumps(all_data),
        ContentType="application/json"
    )

    aggregate_metrics = {
        "aggregate_s": time.time() - t_aggregate_start,
        "list_s": list_s,
        "fetch_s": fetch_s,
        "fetch_threads": threads,
        "max_pool_connections": pool,
        "memory_mb": int(context.memory_limit_in_mb) if context is not None else None,
        "ranks_aggregated": ranks_aggregated,
        "bytes_aggregated": bytes_aggregated,
    }
    s3_client.put_object(
        Bucket=bucket_name,
        Key=metrics_file_key,
        Body=json.dumps(aggregate_metrics),
        ContentType="application/json",
    )

    return {
        "statusCode": 200,
        "body": json.dumps({
            "message": f"Combined data uploaded to {output_file_key}",
            **aggregate_metrics,
        })
    }