from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class SyntheticUPIConfig:
    num_users: int = 900
    num_devices: int = 650
    num_merchants: int = 120
    num_transactions: int = 8000
    fraud_event_ratio: float = 0.16
    start_time: str = "2026-01-01 00:00:00"
    seed: int = 42


def build_synthetic_upi_dataset(config: SyntheticUPIConfig = SyntheticUPIConfig()) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    start_ts = pd.Timestamp(config.start_time)

    users = [f"U{idx:05d}" for idx in range(config.num_users)]
    devices = [f"D{idx:05d}" for idx in range(config.num_devices)]
    merchants = [f"M{idx:04d}" for idx in range(config.num_merchants)]
    rare_merchants = merchants[-max(10, config.num_merchants // 20) :]

    user_profiles = _build_user_profiles(rng, users, devices, merchants)
    events: list[dict[str, Any]] = []
    txn_counter = 0
    current_ts = start_ts

    while txn_counter < config.num_transactions:
        current_ts += timedelta(seconds=int(rng.integers(4, 90)))
        remaining = config.num_transactions - txn_counter

        if remaining > 8 and rng.random() < config.fraud_event_ratio:
            scenario = rng.choice(
                [
                    "mule_chain",
                    "burst_attack",
                    "account_takeover",
                    "warmup_drain",
                ]
            )
            scenario_events, current_ts = _generate_fraud_scenario(
                scenario=scenario,
                current_ts=current_ts,
                users=users,
                merchants=merchants,
                rare_merchants=rare_merchants,
                user_profiles=user_profiles,
                rng=rng,
                start_index=txn_counter,
                max_events=remaining,
            )
        else:
            scenario_events = [
                _generate_legitimate_event(
                    txn_idx=txn_counter,
                    timestamp=current_ts,
                    users=users,
                    user_profiles=user_profiles,
                    merchants=merchants,
                    rng=rng,
                )
            ]

        events.extend(scenario_events)
        txn_counter += len(scenario_events)

    df = pd.DataFrame(events).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def to_paysim_compatible(df: pd.DataFrame) -> pd.DataFrame:
    mapped = df.copy()
    mapped["step"] = ((mapped["timestamp"] - mapped["timestamp"].min()).dt.total_seconds() // 3600).astype(int)
    mapped["type"] = np.where(mapped["merchant_id"].str.startswith("M"), "PAYMENT", "TRANSFER")
    mapped["nameOrig"] = mapped["payer_id"]
    mapped["nameDest"] = mapped["payee_id"]
    mapped["amount"] = mapped["amount"]
    mapped["isFraud"] = mapped["fraud_label"]
    mapped["isFlaggedFraud"] = ((mapped["fraud_label"] == 1) & (mapped["amount"] > 50000)).astype(int)
    return mapped


def _build_user_profiles(
    rng: np.random.Generator,
    users: list[str],
    devices: list[str],
    merchants: list[str],
) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for user in users:
        preferred_devices = list(rng.choice(devices, size=int(rng.integers(1, 4)), replace=False))
        preferred_merchants = list(rng.choice(merchants, size=int(rng.integers(4, 9)), replace=False))
        profiles[user] = {
            "home_hour": int(rng.integers(7, 22)),
            "amount_scale": float(rng.uniform(200, 4500)),
            "preferred_devices": preferred_devices,
            "preferred_merchants": preferred_merchants,
            "beneficiaries": set(rng.choice(users, size=int(rng.integers(4, 12)), replace=False)) - {user},
        }
    return profiles


def _generate_legitimate_event(
    txn_idx: int,
    timestamp: pd.Timestamp,
    users: list[str],
    user_profiles: dict[str, dict[str, Any]],
    merchants: list[str],
    rng: np.random.Generator,
) -> dict[str, Any]:
    payer = str(rng.choice(users))
    payee = _pick_legitimate_payee(payer, users, user_profiles, rng)
    profile = user_profiles[payer]
    device = str(rng.choice(profile["preferred_devices"]))
    merchant = str(rng.choice(profile["preferred_merchants"] + merchants[:20]))

    amount = max(20.0, rng.lognormal(mean=np.log(profile["amount_scale"]), sigma=0.65))
    is_night = timestamp.hour < 6
    status = "failed" if rng.random() < (0.015 if not is_night else 0.04) else "success"

    return {
        "transaction_id": f"TXN{txn_idx:07d}",
        "payer_id": payer,
        "payee_id": payee,
        "amount": round(float(amount), 2),
        "timestamp": timestamp,
        "device_id": device,
        "merchant_id": merchant,
        "channel": "P2M" if merchant.startswith("M") and rng.random() < 0.55 else "P2P",
        "txn_status": status,
        "scenario_family": "legitimate",
        "fraud_label": 0,
    }


def _generate_fraud_scenario(
    scenario: str,
    current_ts: pd.Timestamp,
    users: list[str],
    merchants: list[str],
    rare_merchants: list[str],
    user_profiles: dict[str, dict[str, Any]],
    rng: np.random.Generator,
    start_index: int,
    max_events: int,
) -> tuple[list[dict[str, Any]], pd.Timestamp]:
    if scenario == "mule_chain":
        return _mule_chain_scenario(current_ts, users, rare_merchants, rng, start_index, max_events)
    if scenario == "burst_attack":
        return _burst_attack_scenario(current_ts, users, rare_merchants, rng, start_index, max_events)
    if scenario == "account_takeover":
        return _account_takeover_scenario(current_ts, users, merchants, user_profiles, rng, start_index, max_events)
    return _warmup_drain_scenario(current_ts, users, rare_merchants, rng, start_index, max_events)


def _mule_chain_scenario(
    current_ts: pd.Timestamp,
    users: list[str],
    rare_merchants: list[str],
    rng: np.random.Generator,
    start_index: int,
    max_events: int,
) -> tuple[list[dict[str, Any]], pd.Timestamp]:
    chain_len = min(int(rng.integers(3, 6)), max_events)
    chain = list(rng.choice(users, size=chain_len + 1, replace=False))
    amount = float(rng.uniform(18000, 95000))
    events = []

    for offset in range(chain_len):
        ts = current_ts + timedelta(seconds=int(offset * rng.integers(20, 80)))
        events.append(
            {
                "transaction_id": f"TXN{start_index + offset:07d}",
                "payer_id": chain[offset],
                "payee_id": chain[offset + 1],
                "amount": round(amount * float(rng.uniform(0.85, 1.05)), 2),
                "timestamp": ts,
                "device_id": f"D_MULE_{chain[offset]}",
                "merchant_id": str(rng.choice(rare_merchants)),
                "channel": "P2P",
                "txn_status": "success",
                "scenario_family": "mule_chain",
                "fraud_label": 1,
            }
        )
    return events, events[-1]["timestamp"]


def _burst_attack_scenario(
    current_ts: pd.Timestamp,
    users: list[str],
    rare_merchants: list[str],
    rng: np.random.Generator,
    start_index: int,
    max_events: int,
) -> tuple[list[dict[str, Any]], pd.Timestamp]:
    event_count = min(int(rng.integers(4, 9)), max_events)
    compromised = str(rng.choice(users))
    beneficiaries = list(rng.choice([u for u in users if u != compromised], size=event_count, replace=False))
    rogue_device = f"D_ATTACK_{compromised}"

    events = []
    for offset, payee in enumerate(beneficiaries):
        ts = current_ts + timedelta(seconds=int(offset * rng.integers(6, 20)))
        events.append(
            {
                "transaction_id": f"TXN{start_index + offset:07d}",
                "payer_id": compromised,
                "payee_id": payee,
                "amount": round(float(rng.uniform(9000, 45000)), 2),
                "timestamp": ts,
                "device_id": rogue_device,
                "merchant_id": str(rng.choice(rare_merchants)),
                "channel": "P2P",
                "txn_status": "success",
                "scenario_family": "burst_attack",
                "fraud_label": 1,
            }
        )
    return events, events[-1]["timestamp"]


def _account_takeover_scenario(
    current_ts: pd.Timestamp,
    users: list[str],
    merchants: list[str],
    user_profiles: dict[str, dict[str, Any]],
    rng: np.random.Generator,
    start_index: int,
    max_events: int,
) -> tuple[list[dict[str, Any]], pd.Timestamp]:
    victim = str(rng.choice(users))
    profile = user_profiles[victim]
    payees = list(rng.choice([u for u in users if u != victim], size=min(3, max_events), replace=False))
    rogue_device = f"D_TAKEOVER_{victim}"
    events = []

    failed_attempts = min(2, max_events - 1)
    for offset in range(failed_attempts):
        ts = current_ts + timedelta(seconds=offset * 18)
        events.append(
            {
                "transaction_id": f"TXN{start_index + offset:07d}",
                "payer_id": victim,
                "payee_id": payees[0],
                "amount": round(float(rng.uniform(3000, 12000)), 2),
                "timestamp": ts,
                "device_id": rogue_device,
                "merchant_id": str(rng.choice(merchants[-15:])),
                "channel": "P2P",
                "txn_status": "failed",
                "scenario_family": "account_takeover",
                "fraud_label": 0,
            }
        )

    if len(events) < max_events:
        ts = current_ts + timedelta(seconds=failed_attempts * 18 + 15)
        events.append(
            {
                "transaction_id": f"TXN{start_index + len(events):07d}",
                "payer_id": victim,
                "payee_id": payees[-1],
                "amount": round(float(max(profile["amount_scale"] * 8, rng.uniform(15000, 60000))), 2),
                "timestamp": ts,
                "device_id": rogue_device,
                "merchant_id": str(rng.choice(merchants[-10:])),
                "channel": "P2P",
                "txn_status": "success",
                "scenario_family": "account_takeover",
                "fraud_label": 1,
            }
        )

    return events, events[-1]["timestamp"]


def _warmup_drain_scenario(
    current_ts: pd.Timestamp,
    users: list[str],
    rare_merchants: list[str],
    rng: np.random.Generator,
    start_index: int,
    max_events: int,
) -> tuple[list[dict[str, Any]], pd.Timestamp]:
    payer, payee = rng.choice(users, size=2, replace=False)
    events = []
    warmups = min(3, max_events - 1)

    for offset in range(warmups):
        ts = current_ts + timedelta(minutes=offset * 8)
        events.append(
            {
                "transaction_id": f"TXN{start_index + offset:07d}",
                "payer_id": str(payer),
                "payee_id": str(payee),
                "amount": round(float(rng.uniform(30, 120)), 2),
                "timestamp": ts,
                "device_id": f"D_WARM_{payer}",
                "merchant_id": str(rng.choice(rare_merchants)),
                "channel": "P2P",
                "txn_status": "success",
                "scenario_family": "beneficiary_warmup",
                "fraud_label": 0,
            }
        )

    if len(events) < max_events:
        ts = current_ts + timedelta(minutes=warmups * 8 + int(rng.integers(5, 18)))
        events.append(
            {
                "transaction_id": f"TXN{start_index + len(events):07d}",
                "payer_id": str(payer),
                "payee_id": str(payee),
                "amount": round(float(rng.uniform(25000, 90000)), 2),
                "timestamp": ts,
                "device_id": f"D_WARM_{payer}",
                "merchant_id": str(rng.choice(rare_merchants)),
                "channel": "P2P",
                "txn_status": "success",
                "scenario_family": "beneficiary_drain",
                "fraud_label": 1,
            }
        )

    return events, events[-1]["timestamp"]


def _pick_legitimate_payee(
    payer: str,
    users: list[str],
    user_profiles: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> str:
    known = list(user_profiles[payer]["beneficiaries"])
    if known and rng.random() < 0.78:
        return str(rng.choice(known))

    payee = payer
    while payee == payer:
        payee = str(rng.choice(users))
    if rng.random() < 0.18:
        user_profiles[payer]["beneficiaries"].add(payee)
    return payee
