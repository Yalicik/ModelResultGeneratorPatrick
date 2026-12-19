"""Hand-placed test scenes for the real robot without perception (docs/REALTEST.md).

    scripts/py.sh -m realtest edit     [SCENE.yaml]          top-view editor: place robot, table, bottle, obstacles
    scripts/py.sh -m realtest generate SCENE.yaml [...]      simulated results through PatrickMovementControllers
    scripts/py.sh -m realtest sheet    SCENE.yaml            set-up sheet (tape distances in the robot's frame)
    scripts/py.sh -m realtest compare  runs/real/<scene>     robot log vs the simulated run
    scripts/py.sh -m realtest suite                          index of all scenes, simulated and real results

Scene files are the measurement sheets of deploy/teacher_scene.py (configs/real_scene_example.yaml), kept in
scenes/real/. Everything generated for a scene goes to one bundle folder, runs/real/<scene>/.
"""
