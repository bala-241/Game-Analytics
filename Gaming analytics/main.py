"""
Gaming Behavior Analytics — Master Pipeline
Run this file once to generate data + train all four models.

Usage:
    python main.py
    (from any directory — the script always resolves paths relative to itself)
"""

import sys, os, time

# ── Always resolve paths relative to THIS file, not the working directory ──
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Change working directory to project root so relative CSV paths work correctly
os.chdir(ROOT)

BANNER = """
╔══════════════════════════════════════════════════════╗
║        🎮  GAMING BEHAVIOR ANALYTICS  🎮             ║
║   Player Segmentation · Skill Prediction             ║
║   Churn Detection · Match Outcome Prediction         ║
╚══════════════════════════════════════════════════════╝
"""

def section(title):
    print(f"\n{'═'*56}")
    print(f"  {title}")
    print(f"{'═'*56}")


def main():
    print(BANNER)
    start_total = time.time()

    # ── Step 0: Generate dataset ──────────────────────────────────────────────
    section("STEP 0 · Generating Dataset")
    os.makedirs("data",    exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    from data.generate_dataset import generate_players, aggregate_player_stats

    match_df = generate_players()
    match_df.to_csv("data/match_data.csv", index=False)

    player_df = aggregate_player_stats(match_df)
    player_df.to_csv("data/player_stats.csv", index=False)

    print(f"   ✅  {len(match_df):,} match rows  |  {len(player_df):,} player rows")

    # ── Step 1: Player Segmentation ───────────────────────────────────────────
    section("STEP 1 · Player Segmentation (K-Means)")
    from models.segmentation import run as seg_run
    seg_run()

    # ── Step 2: Skill Prediction ──────────────────────────────────────────────
    section("STEP 2 · Skill Level Prediction")
    from models.skill_prediction import run as skill_run
    skill_run()

    # ── Step 3: Churn Detection ───────────────────────────────────────────────
    section("STEP 3 · Churn / Rage-Quit Detection")
    from models.churn_detection import run as churn_run
    churn_run()

    # ── Step 4: Match Outcome Prediction ──────────────────────────────────────
    section("STEP 4 · Match Outcome Prediction")
    from models.match_prediction import run as match_run
    match_run()

    # ── Done ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - start_total
    print(f"""
╔══════════════════════════════════════════════════════╗
║  ✅  ALL MODULES COMPLETE  ({elapsed:.0f}s total)
╠══════════════════════════════════════════════════════╣
║  Outputs saved to:                                   ║
║    data/                  match_data.csv             ║
║                           player_stats.csv           ║
║    outputs/segmentation/  clusters + plots           ║
║    outputs/skill_prediction/ model + plots           ║
║    outputs/churn_detection/  model + risk scores     ║
║    outputs/match_prediction/ model + plots           ║
╠══════════════════════════════════════════════════════╣
║  Launch Dashboard:                                   ║
║    streamlit run dashboard/app.py                    ║
╚══════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
