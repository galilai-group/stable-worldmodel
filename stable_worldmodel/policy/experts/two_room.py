import numpy as np

from stable_worldmodel.policy import BasePolicy


class TwoRoomExpert(BasePolicy):
    """Expert policy for TwoRoom.

    If the target is in the other room, the agent goes to the center of the
    closest door that it fits through, then to the target. Otherwise it goes
    straight to the target. Actions are unit directions.

    Args:
        action_noise: Standard deviation of Gaussian action noise.
        action_repeat_prob: Accepted for compatibility; it has no effect.
        door_fit_margin: A door fits when its half-size is at least this
            many agent radii.
        door_reach_tol: Distance at which the agent is at the door
            (10.5 if None).
        seed: Seed of the noise sampler.
        **kwargs: Arbitrary keyword arguments passed to ``BasePolicy``.
    """

    def __init__(
        self,
        action_noise: float = 0.0,
        action_repeat_prob: float = 0.0,
        door_fit_margin: float = 1.10,
        door_reach_tol: float | None = None,
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.type = 'expert'
        self.action_noise = float(action_noise)
        self.action_repeat_prob = float(action_repeat_prob)
        self.door_fit_margin = float(door_fit_margin)
        self.door_reach_tol = door_reach_tol
        self.set_seed(seed)

    def set_seed(self, seed: int | None) -> None:
        """Set the random seed for action noise.

        Args:
            seed: The seed value.
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def get_action(self, info_dict, **kwargs):
        s = self.state
        agent = s.agent.position.cpu().numpy().astype(np.float32)
        goal = s.target.position.cpu().numpy().astype(np.float32)
        wall = np.float32(s.wall_pos)
        vertical = s.wall.axis.cpu().numpy().reshape(-1) == 1
        rows = np.arange(len(agent))
        across = np.where(vertical, 0, 1)
        other_room = (agent[rows, across] > wall) != (
            goal[rows, across] > wall
        )

        along = s.door.position.cpu().numpy().astype(np.float32)
        size = s.door.size.cpu().numpy().astype(np.float64)
        radius = s.agent.radius.cpu().numpy().reshape(-1, 1)
        count = s.door.number.cpu().numpy().reshape(-1, 1)
        slots = np.arange(along.shape[1])
        fits = (slots < count) & (
            size >= self.door_fit_margin * radius.astype(np.float64)
        )
        on_wall = np.full_like(along, wall)
        v = vertical[:, None]
        doors = np.stack(
            (np.where(v, on_wall, along), np.where(v, along, on_wall)), -1
        )
        dist = np.linalg.norm(doors - agent[:, None], axis=-1)
        dist = np.where(fits, dist, np.inf)
        best = doors[rows, dist.argmin(1)]
        tol = 10.5 if self.door_reach_tol is None else self.door_reach_tol
        reached = np.linalg.norm(best - agent, axis=-1) <= tol
        via_door = np.where(reached[:, None], goal, best)
        to_wall = np.where(
            v,
            np.stack((np.full_like(goal[:, 1], wall), goal[:, 1]), 1),
            np.stack((goal[:, 0], np.full_like(goal[:, 0], wall)), 1),
        )
        waypoint = np.where(
            other_room[:, None],
            np.where(fits.any(1, keepdims=True), via_door, to_wall),
            goal,
        )

        direction = waypoint - agent
        norm = np.linalg.norm(direction, axis=-1, keepdims=True)
        safe = np.where(norm > 1e-8, norm, 1)
        actions = np.where(norm > 1e-8, direction / safe, 0).astype(np.float32)
        if self.action_noise > 0:
            actions = actions + self.rng.normal(
                0.0, self.action_noise, size=actions.shape
            ).astype(np.float32)
        return np.clip(actions, -1.0, 1.0).astype(np.float32)
