"""Create the Kafka topics (idempotent). Auto-creation is off in the broker on purpose:
partition counts and retention are decided here, not by whoever writes first.

    python -m streaming.topics            create missing topics, list all
    python -m streaming.topics --reset    delete and re-create them (empties the stream)
"""
from __future__ import annotations

from confluent_kafka.admin import AdminClient, NewTopic

from streaming.settings import bootstrap, cfg


def reset_topics(admin: AdminClient) -> None:
    import time

    names = [t["name"] for t in cfg()["kafka"]["topics"].values()]
    existing = [n for n in names if n in admin.list_topics(timeout=15).topics]
    for name, fut in admin.delete_topics(existing).items() if existing else []:
        fut.result()
        print(f"deleted topic {name}")
    while any(n in admin.list_topics(timeout=15).topics for n in names):
        time.sleep(1)


def ensure_topics(reset: bool = False) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap()})
    if reset:
        reset_topics(admin)
    existing = set(admin.list_topics(timeout=15).topics)
    wanted = [NewTopic(t["name"], num_partitions=t["partitions"], replication_factor=1,
                       config={"retention.ms": "3600000", "cleanup.policy": "delete"})
              for t in cfg()["kafka"]["topics"].values() if t["name"] not in existing]
    for name, fut in admin.create_topics(wanted).items() if wanted else []:
        fut.result()
        print(f"created topic {name}")
    import time

    names = [t["name"] for t in cfg()["kafka"]["topics"].values()]
    for _ in range(30):                                  # new topics take a moment to appear
        meta = admin.list_topics(timeout=15)
        if all(n in meta.topics for n in names):
            break
        time.sleep(1)
    for t in cfg()["kafka"]["topics"].values():
        print(f"  {t['name']:14} partitions={len(meta.topics[t['name']].partitions)}")


if __name__ == "__main__":
    import sys

    ensure_topics(reset="--reset" in sys.argv)
