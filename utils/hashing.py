import hashlib


def stable_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
