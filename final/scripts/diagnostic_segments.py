"""Slice the frozen per-user scores by as-of-cutoff history and profiles."""

from collections import defaultdict
import csv
from datetime import date, timedelta

from validate_predictions import PROJECT


METHODS = ("latest_buy_or_sell", "repeat_pop", "als", "ppr")
ORACLE = "oracle_history_ppr_20"
LENGTHS = ("1", "2–3", "4–9", "10+")
UNKNOWN = "Нет данных"


def as_of_profiles(data, source_dir):
    cutoff = data.cutoff.isoformat()
    inclusive_end = (data.cutoff + timedelta(days=1)).isoformat()
    path = source_dir / "customer_information.csv"
    customer = data.starter.latest_before(path, "customerID", inclusive_end)
    risk = {}
    for row in data.starter.rows(path):
        stamp = row["timestamp"]
        questionnaire = row.get("lastQuestionnaireDate", "")[:10]
        if stamp[:10] > cutoff or not questionnaire:
            continue
        try:
            surveyed = date.fromisoformat(questionnaire)
        except ValueError:
            continue
        uid = row["customerID"]
        if surveyed <= data.cutoff and (uid not in risk or stamp > risk[uid]["timestamp"]):
            risk[uid] = row
    return customer, risk


def membership(data, source_dir, own):
    customers, risks = as_of_profiles(data, source_dir)
    groups = {"История": {label: [] for label in LENGTHS}}
    for key, profiles, field in (("Тип клиента", customers, "customerType"),
                                 ("Риск-профиль", risks, "riskLevel")):
        values = {uid: profiles.get(uid, {}).get(field, "").strip() for uid in data.users}
        known = {uid: value for uid, value in values.items() if value and value != "Not_Available"}
        if known:
            dimension = defaultdict(list)
            for uid in data.users:
                dimension[known.get(uid, UNKNOWN)].append(uid)
            groups[key] = dict(sorted(dimension.items()))
    for uid in data.users:
        length = len(own[uid])
        label = "1" if length == 1 else "2–3" if length <= 3 else "4–9" if length <= 9 else "10+"
        groups["История"][label].append(uid)
    return groups


def saved_scores(window, method, users, truth):
    baseline = method == "latest_buy_or_sell"
    path = PROJECT / "outputs" / window / ("baselines" if baseline else method) / "per_user.csv"
    records = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if baseline and row["method"] != method:
                continue
            uid = row["user_id"]
            score = float(row["ndcg_at_10"])
            if uid in records or not 0 <= score <= 1:
                raise ValueError(f"{path}: invalid per-user scores")
            if int(row["relevant_count"]) != len(truth.get(uid, ())):
                raise ValueError(f"{path}: saved truth count differs from starter")
            records[uid] = score
    if set(records) != set(users):
        raise ValueError(f"{path}: user coverage differs from the frozen window")
    return records


def segment_metrics(window, data, truth, partitions, own, oracle, source_dir):
    groups = membership(data, source_dir, own)
    scores = {method: saved_scores(window, method, data.users, truth) for method in METHODS}
    scores[ORACLE] = oracle
    result = {}
    for dimension, labels in groups.items():
        result[dimension] = {}
        for label, users in labels.items():
            total = sum(len(truth.get(uid, ())) for uid in users)
            new = sum(len(partitions[uid]["sell_only"] | partitions[uid]["unseen"]) for uid in users)
            by_method = {}
            for method, values in scores.items():
                records = [{"relevant_count": len(truth.get(uid, ())), "ndcg_at_10": values[uid]}
                           for uid in users]
                summary = data.starter.aggregate(records)
                by_method[method] = {"all": summary["ndcg_at_10"], "nonempty": summary["ndcg_at_10_nonempty"]}
            result[dimension][label] = {
                "users": len(users), "nonempty": sum(bool(truth.get(uid)) for uid in users),
                "new_share": new / total if total else None, "methods": by_method,
            }
    return result
