"""Render the benchmark's existing place goal in Fetch's cameras.

The standard scene hides goal markers from sensor renders. Remove only the
place goal from that list after each scene build."""

from mshab.envs.planner import PlaceSubtask
from mshab.envs.sequential_task import SequentialTaskEnv

_load_scene = SequentialTaskEnv._load_scene


def _load_scene_place_goal_visible(self, options):
    _load_scene(self, options)
    for st, g in zip(self.tp0.subtasks, self.premade_goal_list):
        if isinstance(st, PlaceSubtask) and g is not None:
            self._hidden_objects.remove(g)


SequentialTaskEnv._load_scene = _load_scene_place_goal_visible
