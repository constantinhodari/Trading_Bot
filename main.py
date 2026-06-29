from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="RL Trading System")
    parser.add_argument("--mode", choices=["train", "backtest", "live", "retrain"], default="train")
    parser.add_argument("--ensemble", action="store_true", help="Use PPO/A2C ensemble training")
    parser.add_argument("--multi-timeframe", action="store_true", help="Build multi-timeframe feature sample")
    parser.add_argument("--real-time", action="store_true", help="Use real-time/retraining infrastructure")
    args = parser.parse_args()

    if args.multi_timeframe:
        from config import CFG
        from multi_timeframe_features import MultiTimeframeFeatureExtractor
        from train_ppo import _load_decision_features

        raw, _feat, _cols = _load_decision_features()
        extractor = MultiTimeframeFeatureExtractor(CFG.MULTI_TIMEFRAME_CONFIG["timeframes"])
        mtf = extractor.extract_all_timeframes(raw, CFG.MULTI_TIMEFRAME_CONFIG["align_to"])
        print(f"Built multi-timeframe features: {mtf.shape[0]:,} rows x {mtf.shape[1]:,} columns")
        if args.mode == "train" and not args.ensemble:
            return

    if args.mode == "train":
        if args.ensemble:
            from train_ppo import train_ensemble_walk_forward
            train_ensemble_walk_forward()
        else:
            from train_ppo import train_walk_forward
            train_walk_forward()
    elif args.mode == "backtest":
        from final_holdout_eval import main as final_holdout_main
        final_holdout_main()
    elif args.mode == "retrain":
        from config import CFG
        from continuous_retraining import ContinuousRetrainingSystem

        system = ContinuousRetrainingSystem(CFG.REAL_TIME_CONFIG)
        system.initialize()
        system.run_once()
    elif args.mode == "live":
        from config import CFG
        from continuous_retraining import ContinuousRetrainingSystem

        system = ContinuousRetrainingSystem(CFG.REAL_TIME_CONFIG)
        system.initialize()
        if args.real_time:
            system.run_continuous_retraining()
        else:
            print("Initialized live/retraining system. Add --real-time to start the scheduler loop.")


if __name__ == "__main__":
    main()
