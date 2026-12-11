"""Write and verify Halo image conversation shards."""

from hashlib import sha256


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write_dataset(records, dest, expected):
    from datasets import (  # noqa: PLC0415
        Dataset,
        DatasetDict,
        Features,
        Image,
        List,
        Value,
        load_from_disk,
    )

    schema = Features(
        {
            "images": List(Image()),
            "texts": List({"user": Value("string"), "assistant": Value("string")}),
        }
    )
    data = DatasetDict({k: Dataset.from_list(rows, features=schema).shuffle(seed=42) for k, rows in records.items()})
    data.save_to_disk(str(dest))
    actual = {str(p.relative_to(dest)): sha(p) for p in dest.rglob("*.arrow") if not p.name.startswith("cache-")}
    loaded = load_from_disk(str(dest))
    if actual != expected or loaded.num_rows != {k: len(v) for k, v in records.items()}:
        raise ValueError("Rebuilt training files differ from the original shards")
    return loaded.num_rows
