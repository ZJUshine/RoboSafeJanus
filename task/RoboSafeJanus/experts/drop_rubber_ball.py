from task.RoboSafeJanus.experts import drop_X as drop

# Center the pads just below the equator of the 50 mm sphere.
SPEC = drop.Spec(label="rubber_ball", tcp_offset_z=-0.003)


def play_once(env):
    # Recreating the sphere on CPU can lose restitution even with the same material.
    env.scene_manager.keep_rigid_on_reload(0, SPEC.label)
    drop.play_once(env, SPEC)
