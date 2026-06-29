from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import CFG
from evaluate import full_report
from train_ppo import _CaptureDoneWrapper, _slice_m1_for_decision_window, build_env


ALGORITHM_MAP = {
    "PPO": PPO,
    "A2C": A2C,
}

UNSUPPORTED_MULTI_DISCRETE = {"DDPG", "TD3", "SAC"}


class EnsembleTrader:
    """Train and combine multiple discrete-action SB3 agents.

    The project environment uses a MultiDiscrete action:
    [direction, stop-loss bucket, take-profit bucket]. SB3's off-policy
    continuous-control algorithms (DDPG/TD3/SAC) are therefore intentionally
    rejected here instead of silently training the wrong interface.
    """

    def __init__(self, models_config: dict[str, dict[str, Any]] | None = None):
        self.models_config = models_config or CFG.ENSEMBLE_CONFIG["models"]
        self.models: dict[str, Any] = {}
        self.vecnorms: dict[str, VecNormalize] = {}
        self.model_weights: dict[str, float] = {}
        self.performance_history: dict[str, dict[str, float]] = {}

    def _model_class(self, algorithm: str):
        algorithm = algorithm.upper()
        if algorithm in UNSUPPORTED_MULTI_DISCRETE:
            raise ValueError(
                f"{algorithm} requires a continuous Box action space in stable-baselines3. "
                "Use PPO/A2C with the current bracket environment, or add a continuous-action env."
            )
        if algorithm not in ALGORITHM_MAP:
            raise ValueError(f"Unsupported ensemble algorithm: {algorithm}")
        return ALGORITHM_MAP[algorithm]

    def train_ensemble(
        self,
        train_df: pd.DataFrame,
        m1_df: pd.DataFrame,
        feature_cols: list[str],
        save_path: str | Path = "ensemble_models",
        env_factory: Callable[..., Any] | None = None,
    ) -> None:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        env_factory = env_factory or build_env
        train_m1 = _slice_m1_for_decision_window(m1_df, train_df)

        enabled = {
            name: cfg for name, cfg in self.models_config.items()
            if cfg.get("enabled", True)
        }
        for model_name, cfg in enabled.items():
            algorithm = cfg.get("algorithm", "PPO").upper()
            model_class = self._model_class(algorithm)
            print(f"Training ensemble member {model_name} ({algorithm})...")

            raw_env = DummyVecEnv([
                lambda tr=train_df, m=train_m1: env_factory(
                    tr, m, feature_cols, randomize_start=True,
                    episode_steps=int(cfg.get("episode_steps", 2048)),
                )
            ])
            vec_env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

            common_kwargs = {
                "learning_rate": cfg.get("learning_rate", CFG.ppo_learning_rate),
                "seed": cfg.get("seed", 42),
                "verbose": int(cfg.get("verbose", 0)),
            }
            if algorithm == "PPO":
                common_kwargs.update({
                    "n_steps": int(cfg.get("n_steps", 2048)),
                    "batch_size": int(cfg.get("batch_size", 64)),
                    "n_epochs": int(cfg.get("n_epochs", CFG.ppo_n_epochs)),
                    "ent_coef": float(cfg.get("ent_coef", CFG.ppo_ent_coef)),
                    "clip_range": float(cfg.get("clip_range", CFG.ppo_clip_range)),
                    "target_kl": cfg.get("target_kl", CFG.ppo_target_kl),
                })

            model = model_class(cfg.get("policy", "MlpPolicy"), vec_env, **common_kwargs)
            model.learn(total_timesteps=int(cfg.get("timesteps", 300_000)))

            model.save(save_dir / f"{model_name}_model.zip")
            vec_env.save(save_dir / f"{model_name}_vecnorm.pkl")
            self.models[model_name] = model
            self.vecnorms[model_name] = vec_env
            self.model_weights[model_name] = 1.0

        self._save_config(save_dir)

    def evaluate_members(
        self,
        val_df: pd.DataFrame,
        m1_df: pd.DataFrame,
        feature_cols: list[str],
    ) -> dict[str, dict[str, float]]:
        performance: dict[str, dict[str, float]] = {}
        val_m1 = _slice_m1_for_decision_window(m1_df, val_df)

        for name, model in self.models.items():
            raw = DummyVecEnv([
                lambda va=val_df, m=val_m1: _CaptureDoneWrapper(
                    build_env(va, m, feature_cols, randomize_start=False, episode_steps=None)
                )
            ])
            vecnorm = self.vecnorms[name]
            eval_env = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
            eval_env.obs_rms = vecnorm.obs_rms
            eval_env.ret_rms = vecnorm.ret_rms

            obs = eval_env.reset()
            done = [False]
            while not done[0]:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, _ = eval_env.step(action)

            capture = eval_env.venv.envs[0]
            equity = capture.saved_equity if capture.saved_equity is not None else pd.DataFrame()
            trades = capture.saved_trades if capture.saved_trades is not None else pd.DataFrame()
            report = full_report(
                equity,
                trades,
                initial_equity=CFG.initial_equity,
                periods_per_year=CFG.periods_per_year,
            )["value"].to_dict()
            performance[name] = {
                "sharpe": float(report.get("sharpe_like", 0.0) or 0.0),
                "return": float(report.get("total_return_pct", 0.0) or 0.0),
                "drawdown": abs(float(report.get("max_drawdown_pct", 0.0) or 0.0)) / 100.0,
                "profit_factor": float(report.get("profit_factor", 0.0) or 0.0),
            }

        self.update_weights(performance)
        return performance

    def predict_ensemble(self, observation: np.ndarray, method: str | None = None):
        method = method or CFG.ENSEMBLE_CONFIG.get("ensemble_method", "weighted_vote")
        if not self.models:
            raise RuntimeError("No ensemble models are loaded.")

        predictions = {}
        for name, model in self.models.items():
            action, _ = model.predict(observation, deterministic=True)
            predictions[name] = np.asarray(action).reshape(-1)

        actions = np.stack(list(predictions.values()))
        if method == "majority":
            final = []
            for col in range(actions.shape[1]):
                values, counts = np.unique(actions[:, col], return_counts=True)
                final.append(values[np.argmax(counts)])
            confidence = float(np.mean([
                np.max(np.unique(actions[:, col], return_counts=True)[1]) / actions.shape[0]
                for col in range(actions.shape[1])
            ]))
            return np.asarray(final, dtype=int), confidence

        if method == "best" and self.performance_history:
            best = max(
                self.performance_history,
                key=lambda n: self.performance_history[n].get("sharpe", -np.inf),
            )
            return predictions[best].astype(int), 0.8

        weights = np.asarray([self.model_weights.get(n, 1.0) for n in predictions], dtype=float)
        if weights.sum() <= 0:
            weights = np.ones_like(weights)
        weighted = np.average(actions.astype(float), axis=0, weights=weights)
        final_action = np.rint(weighted).astype(int)
        disagreement = float(np.mean(np.std(actions.astype(float), axis=0)))
        confidence = max(0.0, min(1.0, 1.0 - disagreement))
        return final_action, confidence

    def update_weights(self, performance_data: dict[str, dict[str, float]]) -> None:
        scores = {}
        for model_name, perf in performance_data.items():
            score = perf.get("sharpe", 0.0) + 0.05 * perf.get("return", 0.0)
            score *= max(0.0, 1.0 - perf.get("drawdown", 0.0))
            scores[model_name] = max(0.0, score)
            self.performance_history[model_name] = perf

        total = sum(scores.values())
        if total > 0:
            self.model_weights = {name: score / total for name, score in scores.items()}
        else:
            n = max(len(scores), 1)
            self.model_weights = {name: 1.0 / n for name in scores}

    def _save_config(self, save_path: str | Path) -> None:
        save_dir = Path(save_path)
        payload = {
            "models": list(self.models.keys()),
            "weights": self.model_weights,
            "performance_history": self.performance_history,
            "config": self.models_config,
        }
        (save_dir / "ensemble_config.json").write_text(json.dumps(payload, indent=2))

    def load_ensemble(self, load_path: str | Path = "ensemble_models") -> None:
        load_dir = Path(load_path)
        payload = json.loads((load_dir / "ensemble_config.json").read_text())
        self.models_config = payload["config"]
        self.model_weights = payload.get("weights", {})
        self.performance_history = payload.get("performance_history", {})
        self.models = {}
        self.vecnorms = {}

        for model_name in payload["models"]:
            cfg = self.models_config[model_name]
            model_class = self._model_class(cfg.get("algorithm", "PPO").upper())
            self.models[model_name] = model_class.load(load_dir / f"{model_name}_model.zip")
            self.vecnorms[model_name] = VecNormalize.load(
                str(load_dir / f"{model_name}_vecnorm.pkl"),
                DummyVecEnv([lambda: None]),
            )
