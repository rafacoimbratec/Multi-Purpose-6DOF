"""Run the drone simulator directly or with python -m Drone.main."""
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Drone import config_Rafa as cfg
from Drone.targets import history
from Drone.dashboard import dashboard
from Drone.physics.dynamics_loop import I, check_results, run_simulation
from Drone.visualization import plot_results, visualize_trajectory


def main():

    import matplotlib.pyplot as plt

    time, solution = run_simulation()

    check_results(time, solution)

    cfg.plot_filename.parent.mkdir(parents=True, exist_ok=True)
    overview = plot_results(
        time,
        solution,
        I,
        save_path=cfg.plot_filename
    )

    plt.close(overview)
    target = history(time)
    analysis, seek = dashboard(time, solution, cfg.plot_filename.parent, target)
    if cfg.show_plots:

        viewer = visualize_trajectory(
            time,
            solution,
            length=cfg.body_length_m,
            radius=cfg.body_radius_m,
            mass_kg=cfg.mass_kg,
            inertia_history=I,
            follow_vehicle=True,
            target=target[0],
            show=False
        )

        slider = viewer[1]["time"]
        slider.on_changed(seek)

        def jump(event):
            if event.inaxes in analysis.axes[:9] and event.xdata is not None:
                slider.set_val(round(event.xdata / cfg.dt_s))

        analysis.canvas.mpl_connect("button_press_event", jump)
        plt.show()
    else:
        plt.close(analysis)

if __name__ == "__main__":
    main()
