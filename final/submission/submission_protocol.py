"""Read the two supported protocol schemas and load the pinned starter."""
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import re
import runpy
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
STARTER = FINAL / "vendor/hw9/daria/hw9_ranker/vendor/far-trans/starter.py"
FILENAMES = ("transactions.csv", "asset_information.csv", "customer_information.csv", "close_prices.csv")
FLAT_FIELDS = {
    "cutoff", "end_exclusive", "horizon_days", "cohort", "users_file", "users_sha256", "users",
    "eligible_assets", "nonempty_truth", "selection", "repeat_allowed", "k", "empty_truth", "source_sha256",
}
TEAM_FIELDS = {"starter", "data_directory", "source_csv_sha256", "hw2_protocol_hash", "hw2_users_excluded",
               "rules", "windows"}
TEAM_WINDOW_FIELDS = {
    "purpose", "cutoff", "horizon_days", "end_exclusive", "warm_users_after_hw2_exclusion", "users",
    "users_file", "users_sha256", "nonempty_truth_users", "eligible_assets", "last_label_date",
    "last_label_date_upper_bound_exclusive", "last_label_date_check_passed",
}
TEAM_RULES = {
    "warm": "customer profile before cutoff and at least one historical eligible Buy",
    "eligible_assets": "latest metadata before cutoff and a positive close price before cutoff",
    "history": "strictly before cutoff",
    "truth": "distinct eligible assets bought in [cutoff, end_exclusive)",
    "duplicate_policy": "exclude exact full-row duplicates",
    "negative_transaction_ids": "excluded",
    "empty_truth_ndcg_at_10": 0,
}


@dataclass(frozen=True)
class Protocol:
    schema: str
    cutoff: str
    horizon_days: int
    end_exclusive: str
    cohort: str
    eligible_count: int | None
    source_hashes: dict


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_fields(obj, *, required, allowed, location):
    if not isinstance(obj, dict):
        raise ValueError(f"{location} must be a JSON object")
    missing = sorted(required - obj.keys())
    unknown = sorted(obj.keys() - allowed)
    if missing or unknown:
        raise ValueError(f"{location}: missing fields {missing}; unsupported fields {unknown}")


def validate_digest(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError(f"{field} must be a 64-character SHA-256 hex digest")
    return value.lower()


def read_users(path):
    users = path.read_text(encoding="utf-8-sig").splitlines()
    if not users or len(set(users)) != len(users) or any(not uid or uid != uid.strip() for uid in users):
        raise ValueError("users.txt must contain unique, nonempty IDs, one per line, without surrounding whitespace")
    return users


def read_protocol(path, users_path):
    payload = json.loads(path.read_bytes())
    users = read_users(users_path)
    users_hash = sha256(users_path)
    hashes_key, schema = "source_sha256", "fkn_style"
    if isinstance(payload, dict) and "windows" in payload:
        schema = "team_windows"
        require_fields(payload, required={"rules", "windows"}, allowed=TEAM_FIELDS, location="team protocol")
        rules = payload["rules"]
        require_fields(rules, required=set(TEAM_RULES) | {"cohort", "repeat_allowed", "k"},
                       allowed=set(TEAM_RULES) | {"cohort", "repeat_allowed", "k", "candidate_count",
                                                  "user_cap", "user_order", "seed"}, location="team rules")
        for key, expected in TEAM_RULES.items():
            if rules[key] != expected:
                raise ValueError(f"Unsupported team rule {key}={rules[key]!r}")
        windows = payload["windows"]
        if not isinstance(windows, dict) or not windows:
            raise ValueError("team protocol windows must be a nonempty JSON object")
        matched = []
        for name, window in windows.items():
            require_fields(window, required={"cutoff", "horizon_days", "users_sha256"},
                           allowed=TEAM_WINDOW_FIELDS, location=f"team protocol windows.{name}")
            if validate_digest(window["users_sha256"], f"windows.{name}.users_sha256") == users_hash:
                matched.append(window)
        if len(matched) != 1:
            raise ValueError("users.txt SHA-256 must match exactly one declared team window")
        settings = {**matched[0], **{key: rules[key] for key in ("cohort", "k", "repeat_allowed")}}
        hashes_key = "source_csv_sha256"
    else:
        require_fields(payload, required={"cutoff", "horizon_days", "cohort", "repeat_allowed", "k"},
                       allowed=FLAT_FIELDS, location="flat protocol")
        settings = payload
        if "empty_truth" in settings and settings["empty_truth"] != "zero in primary mean":
            raise ValueError("Unsupported empty_truth rule; expected 'zero in primary mean'")

    cutoff = settings["cutoff"]
    try:
        day = date.fromisoformat(cutoff)
    except (TypeError, ValueError) as error:
        raise ValueError("cutoff must use YYYY-MM-DD") from error
    if day.isoformat() != cutoff:
        raise ValueError("cutoff must use YYYY-MM-DD")
    horizon = settings["horizon_days"]
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon_days must be a positive integer")
    end = (day + timedelta(days=horizon)).isoformat()
    if "end_exclusive" in settings and settings["end_exclusive"] != end:
        raise ValueError(f"end_exclusive must equal cutoff + horizon_days ({end})")
    if settings["cohort"] not in ("warm", "all"):
        raise ValueError("Unsupported cohort; expected 'warm' or 'all'")
    if type(settings["k"]) is not int or settings["k"] != 10 or settings["repeat_allowed"] is not True:
        raise ValueError("The frozen method requires k=10 and repeat_allowed=true")
    if "users_sha256" in settings and validate_digest(settings["users_sha256"], "users_sha256") != users_hash:
        raise ValueError("users.txt SHA-256 differs from the protocol")
    if "users" in settings and (type(settings["users"]) is not int or settings["users"] != len(users)):
        raise ValueError(f"Protocol users differs from the {len(users)} IDs in users.txt")
    eligible_count = settings.get("eligible_assets")
    if "eligible_assets" in settings and (type(eligible_count) is not int or eligible_count < 10):
        raise ValueError("eligible_assets must be an integer of at least 10")
    source = payload.get(hashes_key, {})
    require_fields(source, required=set(), allowed=set(FILENAMES), location=hashes_key)
    source_hashes = {name: validate_digest(digest, f"{hashes_key}.{name}") for name, digest in source.items()}
    return Protocol(schema, cutoff, horizon, end, settings["cohort"], eligible_count, source_hashes), users


def check_sources(data_dir, expected):
    actual = {name: sha256(data_dir / name) for name in FILENAMES}
    for name, digest in expected.items():
        if actual[name] != digest:
            raise ValueError(f"Dataset SHA-256 mismatch for {name}: expected {digest}, got {actual[name]}")
    return actual


def load_lock():
    path = HERE / "frozen_config.json"
    expected = validate_digest((HERE / "frozen_config.sha256").read_text(encoding="ascii").split()[0],
                               "frozen_config.sha256")
    if sha256(path) != expected:
        raise ValueError("frozen_config.json SHA-256 differs from frozen_config.sha256")
    return json.loads(path.read_bytes()), expected


def load_starter(expected_lf_sha):
    canonical = STARTER.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(canonical).hexdigest() != expected_lf_sha:
        raise ValueError("Vendored starter SHA-256 differs from the frozen configuration")
    return SimpleNamespace(**runpy.run_path(str(STARTER)))


def pre_cutoff_data(starter, data_dir, protocol, *, events=False):
    namespace = starter.load_data.__globals__
    original_rows = namespace["rows"]

    def past_rows(path):
        return (row for row in original_rows(path) if row["timestamp"][:10] < protocol.cutoff)

    namespace["rows"] = past_rows
    try:
        assets, profiles, history, truth, end, excluded = starter.load_data(
            data_dir, protocol.cutoff, protocol.horizon_days)
        if truth or end != protocol.end_exclusive:
            raise ValueError("Starter returned labels or an unexpected time window during prediction")
        if len(assets) < 10 or (protocol.eligible_count is not None and len(assets) != protocol.eligible_count):
            raise ValueError(f"Eligible assets differ from the protocol or are insufficient: found {len(assets)}")
        retained_events = starter.scan_recent_events(data_dir, protocol.cutoff, assets) if events else None
        return assets, profiles, history, retained_events, excluded
    finally:
        namespace["rows"] = original_rows
