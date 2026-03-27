"""
Gaming Behavior Analytics — Dataset Generator
Simulates realistic player stats for 1000 players across 50 matches each.
"""

import numpy as np
import pandas as pd
import random

np.random.seed(42)
random.seed(42)

NUM_PLAYERS = 1000
MATCHES_PER_PLAYER = 50

# ─── Player archetypes ───────────────────────────────────────────────────────
ARCHETYPES = {
    "casual":      dict(kd=(0.5, 0.3),  acc=(0.30, 0.08), session=(25, 10), win_rate=(0.40, 0.10)),
    "competitive": dict(kd=(1.8, 0.4),  acc=(0.58, 0.07), session=(55, 15), win_rate=(0.58, 0.09)),
    "aggressive":  dict(kd=(1.2, 0.5),  acc=(0.42, 0.10), session=(45, 12), win_rate=(0.50, 0.10)),
    "strategic":   dict(kd=(1.1, 0.3),  acc=(0.50, 0.08), session=(60, 10), win_rate=(0.62, 0.08)),
}
ARCHETYPE_WEIGHTS = [0.35, 0.25, 0.25, 0.15]


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def generate_players():
    rows = []
    archetype_list = list(ARCHETYPES.keys())

    for pid in range(1, NUM_PLAYERS + 1):
        archetype = np.random.choice(archetype_list, p=ARCHETYPE_WEIGHTS)
        p = ARCHETYPES[archetype]

        base_kd       = max(0.1, np.random.normal(*p["kd"]))
        base_acc      = clamp(np.random.normal(*p["acc"]), 0.05, 0.95)
        base_session  = max(5, np.random.normal(*p["session"]))
        base_win_rate = clamp(np.random.normal(*p["win_rate"]), 0.05, 0.95)

        # Churn signal: ~20 % of players show declining engagement
        is_churning = random.random() < 0.20
        churn_start = random.randint(30, 45) if is_churning else MATCHES_PER_PLAYER + 1

        for match in range(1, MATCHES_PER_PLAYER + 1):
            decay = max(0, (match - churn_start) / 20) if is_churning else 0

            kills    = max(0, int(np.random.poisson(base_kd * 5) * (1 - decay * 0.3)))
            deaths   = max(1, int(np.random.poisson(5)))
            assists  = max(0, int(np.random.poisson(2)))
            accuracy = clamp(base_acc + np.random.normal(0, 0.03) - decay * 0.05, 0.01, 0.99)
            session  = max(5, base_session + np.random.normal(0, 5) - decay * 10)
            damage   = max(0, int(kills * np.random.uniform(80, 150)))
            headshots = max(0, int(kills * clamp(np.random.normal(0.25, 0.07), 0, 0.6)))
            won      = int(random.random() < clamp(base_win_rate - decay * 0.1, 0.05, 0.95))
            loss_streak = 0  # computed below per player

            rows.append({
                "player_id":    pid,
                "match_id":     match,
                "archetype":    archetype,
                "kills":        kills,
                "deaths":       deaths,
                "assists":      assists,
                "accuracy":     round(accuracy, 4),
                "session_mins": round(session, 1),
                "damage":       damage,
                "headshots":    headshots,
                "won":          won,
                "is_churning":  int(is_churning),
            })

    df = pd.DataFrame(rows)

    # ── Derived features ─────────────────────────────────────────────────────
    df["kd_ratio"]      = (df["kills"] / df["deaths"]).round(3)
    df["hs_rate"]       = (df["headshots"] / df["kills"].replace(0, 1)).round(3)
    df["damage_per_kill"] = (df["damage"] / df["kills"].replace(0, 1)).round(1)

    # Rolling loss streak (per player)
    def compute_loss_streak(group):
        streak, streaks = 0, []
        for won in group["won"]:
            streak = 0 if won else streak + 1
            streaks.append(streak)
        group["loss_streak"] = streaks
        return group

    df = df.sort_values(["player_id","match_id"])
    streaks = []
    for pid, grp in df.groupby("player_id"):
        s = 0
        for w in grp["won"]:
            s = 0 if w else s + 1
            streaks.append(s)
    df["loss_streak"] = streaks
    df = df  # no-op placeholder

    return df


def aggregate_player_stats(df):
    """Create one-row-per-player summary used for ML models."""
    agg = df.groupby("player_id").agg(
        archetype       = ("archetype", "first"),
        is_churning     = ("is_churning", "first"),
        avg_kills       = ("kills", "mean"),
        avg_deaths      = ("deaths", "mean"),
        avg_assists     = ("assists", "mean"),
        avg_accuracy    = ("accuracy", "mean"),
        avg_session     = ("session_mins", "mean"),
        avg_damage      = ("damage", "mean"),
        avg_kd          = ("kd_ratio", "mean"),
        avg_hs_rate     = ("hs_rate", "mean"),
        win_rate        = ("won", "mean"),
        total_matches   = ("match_id", "count"),
        avg_loss_streak = ("loss_streak", "mean"),
        max_loss_streak = ("loss_streak", "max"),
    ).reset_index()

    agg["avg_kills"]    = agg["avg_kills"].round(2)
    agg["avg_kd"]       = agg["avg_kd"].round(3)
    agg["avg_accuracy"] = agg["avg_accuracy"].round(4)
    agg["win_rate"]     = agg["win_rate"].round(4)

    # Skill label (target for skill prediction)
    conditions = [
        agg["avg_kd"] >= 1.5,
        agg["avg_kd"] >= 1.0,
        agg["avg_kd"] >= 0.6,
    ]
    agg["skill_label"] = np.select(conditions, ["Elite", "Skilled", "Intermediate"], default="Beginner")

    return agg


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    print("⚙️  Generating match-level data …")
    match_df = generate_players()
    match_df.to_csv("data/match_data.csv", index=False)
    print(f"   ✅ match_data.csv  — {len(match_df):,} rows")

    print("⚙️  Aggregating player stats …")
    player_df = aggregate_player_stats(match_df)
    player_df.to_csv("data/player_stats.csv", index=False)
    print(f"   ✅ player_stats.csv — {len(player_df):,} rows")

    print("\n📊 Quick peek:")
    print(player_df[["player_id","archetype","avg_kd","win_rate","skill_label","is_churning"]].head(10).to_string(index=False))
