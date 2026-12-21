"""Synthetic SPI v3 snapshot reader; no real user data or external services."""
import hashlib
import json
import pathlib
import sys

marker = pathlib.Path(sys.argv[1])
snapshot = None
for line in sys.stdin:
    message = json.loads(line)
    kind = message["type"]
    if kind == "describe":
        response = {"type": "manifest", "spi_version": 3, "provider_id": "snapshot-fixture",
                    "provider_version": "1", "protocol": "bliss-guidance-jsonl-v3",
                    "capabilities": [], "channels": [{"channel": "rating", "scopes": ["global"],
                    "supported_host_policies": ["bounded_influence", "target_share"]}]}
    elif kind == "prepare":
        for selected in message["selected_channels"]:
            if selected["policy"] == "target_share":
                assert selected["weight"] == 0 and selected["target_percent"] == 75
        resource, = message["resources"]
        assert resource["consistency"]["kind"] == "snapshot"
        snapshot = open(resource["path"], "rb")
        digest = hashlib.sha256(snapshot.read()).hexdigest()
        assert resource["consistency"]["generation"] == "sha256:" + digest
        response = {"type": "prepared", "provider_id": "snapshot-fixture", "snapshot_id": digest,
                    "diagnostics": {}}
    elif kind == "score":
        assert snapshot is not None and not snapshot.closed
        response = {"type": "scores", "provider_id": "snapshot-fixture",
                    "request_id": message["request_id"], "diagnostics": {},
                    "signals": [{"candidate_id": c["candidate_id"], "channel": "rating", "scope": "global",
                                 "score": 0.5, "confidence": 1} for c in message["candidates"]]}
    elif kind == "close":
        snapshot.close()
        marker.write_text("reader closed", encoding="utf-8")
        response = {"type": "closed", "provider_id": "snapshot-fixture"}
    else:
        raise ValueError(kind)
    print(json.dumps(response), flush=True)
    if kind == "close":
        break
