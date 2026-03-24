from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import RLConfig
from ..mlp import MLPRegressor


class ContextualBanditAgent:
    def __init__(self, input_dim: int, config: RLConfig) -> None:
        self.config = config
        self.model = MLPRegressor(
            input_dim=input_dim,
            hidden_sizes=config.hidden_sizes,
            output_dim=len(config.action_names),
            learning_rate=config.learning_rate,
            l2=config.l2,
            seed=config.seed,
        )

    def fit(self, state_matrix: np.ndarray, reward_table: np.ndarray) -> dict[str, float]:
        clipped_rewards = np.clip(
            reward_table.astype(np.float32),
            -self.config.reward_clip,
            self.config.reward_clip,
        )
        self.model.fit(
            features=state_matrix,
            targets=clipped_rewards,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
        )
        return {
            "final_loss": float(self.model.loss_history[-1]) if self.model.loss_history else 0.0,
            "epochs": float(self.config.epochs),
        }

    def predict_scores(self, state_matrix: np.ndarray) -> np.ndarray:
        return self.model.predict(state_matrix)

    def choose_actions(self, state_matrix: np.ndarray) -> list[str]:
        action_indices = self.predict_scores(state_matrix).argmax(axis=1)
        return [self.config.action_names[int(index)] for index in action_indices]

    def save(self, path: Path) -> None:
        self.model.save(path)
