"""Undercutting screen for the accepted Stage-2 profiles.

For every profile that passed the one-start unilateral deviation audit of
``run_clean_stage2_factorial.py``, each exporter route with idle capacity
(> 1 GW), near-zero flow (<= 1 GW) and a margin above 50 USD/kW is tested with
single-route offer cuts of 1, 5 and 20 USD/kW below the destination's
price-setting level and with an 11-point grid between manufacturing cost and
the current offer.  Every trial is re-cleared with the nested lower-level
market.  A profile is rejected if any trial improves the exporter's clean
objective by more than 1%.

Usage:
    python scripts/undercut_screen.py outputs/<clean_stage2_factorial_run>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import model_main as mm
from model import run_gs
from model.data_prep import load_data_from_excel
from scripts.audit_selected_equilibrium import _economic_objective
from scripts.nested_market_audit import solve_nested_market
from scripts.run_clean_stage2_factorial import (
    DEFAULT_INPUT,
    assert_clean_objective,
    clean_configuration,
)
from scripts.search_nested_equilibrium import _sync_quantity

PERIODS = ("2025", "2030", "2035", "2040")
EPSILONS = (1.0, 5.0, 20.0)
FIELDS = (
    "player", "profile", "importer", "period", "deviation_type", "new_offer",
    "reference_objective", "deviation_objective", "relative_gain_percent",
    "export_volume_change_gw", "domestic_price_change_usd_per_kw",
    "importer_price_change_usd_per_kw", "reference_export_gw",
    "deviation_export_gw", "optimizer_success", "notes",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rows_to_map(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple[str, ...], float]:
    return {tuple(str(row[k]) for k in keys): float(row["value"]) for row in rows}


def load_data(run_dir: Path, input_path: Path):
    protocol = read_json(run_dir / "manifest.json")["protocol"]
    digest = hashlib.sha256(input_path.read_bytes()).hexdigest().upper()
    if digest != str(protocol["input_sha256"]).upper():
        raise ValueError("Input workbook hash differs from run manifest")
    cfg = clean_configuration(input_path, float(protocol["terminal_salvage_fraction"]))
    data = load_data_from_excel(str(input_path), params_region_sheet=cfg.params_region_sheet)
    run_gs._apply_data_overrides(data, cfg)
    assert_clean_objective(data)
    for key in ("fix_q_offer_to_kcap", "fix_a_bid_to_true_dem"):
        if not bool((data.settings or {}).get(key)):
            raise ValueError(f"Expected {key}=True")
    return data


def load_profile(status_path: Path, data):
    status = read_json(status_path)
    # The selected sweep checkpoint sits next to status.json.
    selected = Path(str(status["selected_profile"]).replace("\\", "/")).name
    ending = read_json(status_path.parent / selected)["ending_profile"]
    strategy = ending["strategy"]
    state = {
        "dK_net": rows_to_map(strategy["dK_net"], ("region", "time")),
        "p_offer": rows_to_map(strategy["p_offer"], ("exporter", "importer", "time")),
        "a_bid": {
            (r, t): mm._true_demand_intercept(data, r, t)
            for r in data.regions for t in data.times
        },
        "Q_offer": {},
    }
    _sync_quantity(data, state)
    return state, ending


def changed_state(reference: dict, player: str, changes: dict[tuple[str, str], float], data):
    state = {name: dict(values) for name, values in reference.items()}
    for (importer, period), offer in changes.items():
        if importer == player:
            raise ValueError("Domestic offer is fixed at manufacturing cost")
        upper = float(data.p_offer_ub[(player, importer)])
        state["p_offer"][(player, importer, period)] = min(max(float(offer), 0.0), upper)
    _sync_quantity(data, state)
    return state


def record(result_rows: list[dict], *, data, profile_id: str, player: str,
           importer: str, period: str, deviation_type: str, new_offer: float | str,
           reference: dict, market_ref: dict, objective_ref: float,
           candidate: dict, optimizer_success: bool | str = "", notes: str = "") -> dict:
    market_new, diagnostic = solve_nested_market(data, candidate, market_ref)
    if max(diagnostic["max_balance_residual"], diagnostic["max_capacity_violation"],
           diagnostic["max_positive_flow_stationarity"]) > 1e-5:
        raise RuntimeError(f"Market residual too large for {profile_id}/{player}: {diagnostic}")
    value = _economic_objective(data, candidate, market_new, player)
    gain = 100.0 * (value - objective_ref) / max(abs(objective_ref), 1.0)
    ref_export = sum(float(market_ref["x"][(player, i, period)]) for i in data.regions if i != player)
    new_export = sum(float(market_new["x"][(player, i, period)]) for i in data.regions if i != player)
    row = {
        "player": player, "profile": profile_id, "importer": importer,
        "period": period, "deviation_type": deviation_type, "new_offer": new_offer,
        "reference_objective": objective_ref, "deviation_objective": value,
        "relative_gain_percent": gain, "export_volume_change_gw": new_export - ref_export,
        "domestic_price_change_usd_per_kw": market_new["lam"][(player, period)] - market_ref["lam"][(player, period)],
        "importer_price_change_usd_per_kw": (
            market_new["lam"][(importer, period)] - market_ref["lam"][(importer, period)]
            if importer in data.regions else ""
        ),
        "reference_export_gw": ref_export, "deviation_export_gw": new_export,
        "optimizer_success": optimizer_success, "notes": notes,
    }
    result_rows.append(row)
    return row


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def offer_target(data, reference: dict, market: dict, player: str,
                 importer: str, period: str, epsilon: float) -> float:
    landed = float(market["lam"][(importer, period)])
    shipping = float(data.c_ship[(player, importer)])
    current = float(reference["p_offer"][(player, importer, period)])
    return min(current, landed - shipping - epsilon)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="Output folder of run_clean_stage2_factorial.py")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Defaults to <run_dir>/undercut_screen")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out = (args.out_dir or run_dir / "undercut_screen").resolve()
    out.mkdir(parents=True, exist_ok=True)

    data = load_data(run_dir, args.input.resolve())
    rows, summary = [], []
    for status_path in sorted(run_dir.glob("*/*/status.json")):
        if read_json(status_path).get("status") != "accepted":
            continue
        profile_id = f"{status_path.parent.parent.name}/{status_path.parent.name}"
        state, ending = load_profile(status_path, data)
        flows = rows_to_map(ending["market"]["trade_flows"], ("exporter", "importer", "time"))
        prices = rows_to_map(ending["market"]["clearing_prices"], ("region", "time"))
        caps = rows_to_map(ending["capacities"], ("player", "time"))
        market, _ = solve_nested_market(data, state)
        best_gain, best_case, flagged = float("-inf"), "", 0
        for exporter in data.regions:
            for period in PERIODS:
                idle = caps[(exporter, period)] - sum(flows[(exporter, i, period)] for i in data.regions)
                if idle <= 1.0:
                    continue
                cost = float(data.c_man_t[(exporter, period)])
                for importer in data.regions:
                    if importer == exporter:
                        continue
                    flow = max(flows[(exporter, importer, period)], 0.0)
                    margin = prices[(importer, period)] - float(data.c_ship[(exporter, importer)]) - cost
                    if flow > 1.0 or margin <= 50.0:
                        continue
                    flagged += 1
                    objective = _economic_objective(data, state, market, exporter)
                    current = float(state["p_offer"][(exporter, importer, period)])
                    tests = [(f"screen_undercut_eps_{e:g}", offer_target(
                        data, state, market, exporter, importer, period, e)) for e in EPSILONS]
                    tests += [(f"screen_grid_{s:02d}_of_10", cost + (current - cost) * s / 10.0)
                              for s in range(11)]
                    for label, offer in tests:
                        trial = changed_state(state, exporter, {(importer, period): offer}, data)
                        row = record(rows, data=data, profile_id=profile_id, player=exporter,
                                     importer=importer, period=period, deviation_type=label,
                                     new_offer=offer, reference=state, market_ref=market,
                                     objective_ref=objective, candidate=trial,
                                     notes=f"idle={idle:.3f}; screen_margin={margin:.3f}")
                        if row["relative_gain_percent"] > best_gain:
                            best_gain = row["relative_gain_percent"]
                            best_case = f"{exporter}->{importer}/{period}/{label}"
        verdict = "not an equilibrium" if best_gain > 1.0 else "equilibrium at 1% tolerance"
        summary.append({"profile": profile_id, "flagged_routes": flagged,
                        "best_gain_percent": best_gain if flagged else "",
                        "best_case": best_case, "verdict": verdict})
        print(f"{profile_id}: flagged={flagged} best={best_gain:.3f}% ({best_case}) -> {verdict}", flush=True)
        write_csv(out / "results.csv", rows, FIELDS)
    write_csv(out / "summary.csv", summary,
              ("profile", "flagged_routes", "best_gain_percent", "best_case", "verdict"))
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
