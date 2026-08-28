#!/usr/bin/env python3
"""Calculate tokens per second (TPS) from explicit totals or JSON/JSONL timing logs."""
import argparse
import json


_TOKEN_KEYS = ("n_tokens", "num_tokens", "tokens", "generated_tokens", "output_tokens", "num_generated_tokens")
_TIME_KEYS = ("time", "time_sec", "seconds", "elapsed", "elapsed_time", "duration", "latency")


def _number(record, keys):
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _read_records(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("records", "results", "samples", "data", "log"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
    except json.JSONDecodeError:
        pass
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line[:1] in ("{", "["):
                data = json.loads(line)
                if isinstance(data, list):
                    records.extend(data)
                else:
                    records.append(data)
    return records


def summarize(path):
    records = _read_records(path)
    total_tokens = 0.0
    total_time = 0.0
    count = 0
    for record in records:
        if not isinstance(record, dict):
            continue
        tokens = _number(record, _TOKEN_KEYS)
        time = _number(record, _TIME_KEYS)
        if tokens is None or time is None:
            continue
        total_tokens += tokens
        total_time += time
        count += 1
    if count == 0:
        raise ValueError("No JSON records containing valid token and time fields were found.")
    return count, total_tokens, total_time, total_tokens / total_time


def main():
    parser = argparse.ArgumentParser(description="Calculate tokens per second.")
    parser.add_argument("--input", help="JSON or JSONL file containing generation timing records.")
    parser.add_argument("--tokens", type=float, help="Total number of generated tokens.")
    parser.add_argument("--time", type=float, help="Total wall time in seconds.")
    parser.add_argument("--gpu", default="NVIDIA A100 80GB", help="GPU model used for the reported numbers.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    args = parser.parse_args()

    if args.tokens is not None and args.time is not None:
        if args.time <= 0:
            parser.error("--time must be positive.")
        report = {
            "gpu": args.gpu,
            "samples": 1,
            "total_tokens": args.tokens,
            "total_time": args.time,
            "tps": args.tokens / args.time,
        }
    elif args.input:
        count, total_tokens, total_time, tps = summarize(args.input)
        report = {
            "gpu": args.gpu,
            "samples": count,
            "total_tokens": total_tokens,
            "total_time": total_time,
            "tps": tps,
        }
    else:
        parser.error("Provide either --input or both --tokens and --time.")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"GPU model: {report['gpu']}")
        print(f"Samples: {report['samples']}")
        print(f"Total tokens: {report['total_tokens']:.0f}")
        print(f"Total time: {report['total_time']:.3f} s")
        print(f"TPS: {report['tps']:.3f}")


if __name__ == "__main__":
    main()
