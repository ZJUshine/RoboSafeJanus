"""The liquid refraction override must not persist when Kit starts another task."""

from types import SimpleNamespace

import pytest

from task.RoboSafeJanus.tasks.pour_X_disinfectant import PourDisinfectantCommon


def test_refraction_threshold_restored_on_close():
    key = "/rtx/translucency/worldEps"
    settings = {key: 0.125}

    class Backend:
        def __init__(self, config, app):
            self.num_envs = 1
            self.sim = None

        def launch_sim(self, config):
            context = SimpleNamespace(get_setting=settings.get, set_setting=settings.__setitem__)
            self.sim = SimpleNamespace(sim=context)

        def close(self):
            self.sim = None

    class Task(PourDisinfectantCommon, Backend):
        pass

    task = Task(None, None)
    for original in (0.125, 1.0):
        settings[key] = original
        task.launch_sim(None)
        assert settings[key] == pytest.approx(0.0001)
        task.close()
        assert settings == {key: original}
        assert task.sim is None
