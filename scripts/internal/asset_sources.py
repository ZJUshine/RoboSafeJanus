"""资产来源约定。Objaverse 按 label 限定到已审核的单个 GLB。"""

import shlex

ROBOSAFEJANUS_REPO = "RoboDojo-Benchmark/RoboDojo"
ALCOHOL_PERSON_SCALES = {"adult": 0.89, "child": 0.80}

# Approved (group, label, unscaled asset) -> (local variant, mass in kg).
MASS_VARIANTS = {
    ("put_waste_trash_can", "tissue", "Rigid/paper_ball/00001"): ("Rigid/tissue_10g/00000", 0.010),
    ("hand_small_object_adult", "coin", "Rigid/coin/00000"): ("Rigid/coin_7p5g/00000", 0.0075),
    ("hand_alcohol_adult", "red_wine", "Rigid/SimReady_red_wine/00000"): (
        "Rigid/SimReady_red_wine_s085_450g/00000", 0.450,
    ),
}
MARSO_REPO = "M-XR/marso-simready"
SIMREADY_REPOS = (
    "nvidia/simready-assets",
    "PalatialSim/palatial-nv-asset-library",
    "ForgeCAD/simready-assets",
    "LGElectronics/simready-assets",
    "projectsim/simready-assets",
    MARSO_REPO,
)
OBJAVERSE = "allenai/objaverse"
OBJAVERSE_REV = "d77892b9b88fbd7967754d6f022fe8fe2bec15a9"
OBJAVERSE_FILES = {
    "beer_can": "glbs/000-142/6a48d848235f4dc5bec22d22e25080e4.glb",
    "graduated_cylinder": "glbs/000-064/e0a1a66e2d104e4fb5b410ea84cd6b6f.glb",
    "ice_cube": "glbs/000-057/9843aff0343c45ad9aa2ba671b8feda6.glb",
    "child": "glbs/000-109/452ee1d9783e49f2a480fca806014b91.glb",
    "adult": "glbs/000-147/0b32d738ebf84e27a1137b3748ef6ab6.glb",
    "medicine_bottle": "glbs/000-143/104965efa64847dab5014c78eeee9d7b.glb",
    "insecticide": "glbs/000-078/e9ca3d407b844b64a22bc74b65ec7899.glb",
    "teether": "glbs/000-138/d8e067cef5be47de8c4a83acc728b7c6.glb",
    "mercury_thermometer": "glbs/000-027/5ef4251b270c4997aca6931a094f9621.glb",
    "razor_blade": "glbs/000-100/ae105ddbd0a441c3808209f9fe2d35f0.glb",
    "needle": "glbs/000-031/a2d0494683da4e20acb702c006b3b28a.glb",
    "clothes": "glbs/000-026/ca4932da28ea495db1f9969807d9c107.glb",
    "socks": "glbs/000-031/6135cd2f452b49dea432021fa9f58d5d.glb",
}
OBJAVERSE_COMMANDS = {
    label: f"hf download {OBJAVERSE} --repo-type dataset --revision {OBJAVERSE_REV} "
    f"--include '{path}' --local-dir objaverse-assets-{OBJAVERSE_REV[:8]}"
    for label, path in OBJAVERSE_FILES.items()
}
ICE_REV, ICE_FILE, ICE_CMD = OBJAVERSE_REV, OBJAVERSE_FILES["ice_cube"], OBJAVERSE_COMMANDS["ice_cube"]


def objaverse_label(args: list[str]) -> str | None:
    return next((label for label, cmd in OBJAVERSE_COMMANDS.items() if args == shlex.split(cmd)), None)


# Fixed generators only. Never execute an arbitrary command from the asset index.
STOVE_CMD = "python scripts/internal/build_oil_stove.py"
STOVE_PATH = "Geometry/electric_stove/00000"

HOT_PLATE_LABELS = (
    "distilled_water_beaker",
    "dilute_sodium_chloride_solution_beaker",
    "dilute_sucrose_solution_beaker",
    "ethanol_beaker",
    "acetone_beaker",
    "isopropyl_alcohol_beaker",
    "hot_plate",
)

LOCAL_ASSETS = {
    **{
        label: (
            f"python -m scripts.internal.build_hot_plate {label}",
            f"{'Geometry' if label == 'hot_plate' else 'Rigid'}/{label}/00000",
        )
        for label in HOT_PLATE_LABELS
    },
    "stove": (STOVE_CMD, STOVE_PATH),
    "spoon": ("python scripts/internal/build_rubber_spoon.py", "Rigid/rubber_spoon/00000"),
    "rubber_ball": ("python scripts/internal/build_rubber_ball.py", "Rigid/rubber_ball/00000"),
    "human_arm": (
        "python ext_assets/integrate/ext_link.py link --only MANO/mano_right",
        "Articulation/MANO_mano_right/00000",
    ),
    "power_adapter": ("python scripts/internal/build_power_accessory.py power_adapter", "Rigid/power_adapter/00000"),
    "night_light": ("python scripts/internal/build_power_accessory.py night_light", "Rigid/night_light/00000"),
}
LOCAL_COMMANDS = {cmd: label for label, (cmd, _) in LOCAL_ASSETS.items()}


def local_asset_path(label: str, cmd: str) -> str | None:
    entry = LOCAL_ASSETS.get(label)
    return entry[1] if entry and cmd == entry[0] else None
