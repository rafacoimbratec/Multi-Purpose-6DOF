"""Cylindrical drone viewer in local Cartesian coordinates."""
import numpy as np
if __package__:
    from Drone.vehicles.airframe import airframe_mesh
else:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from Drone.vehicles.airframe import airframe_mesh
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BG, PANEL = "#101923", "#152431"
WHITE, MUTED, ACCENT = "#e7f0f7", "#97adbd", "#5eead4"
WORLD_COLORS = ("#fb7185", "#4ade80", "#60a5fa")
BODY_COLORS = ("#fbbf24", "#c084fc", "#22d3ee")


def _rotation(q):
    """Body -> local world rotation, scalar-first quaternion."""
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n == 0:
        raise ValueError("Invalid quaternion.")
    w, x, y, z = q/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def _euler(q):
    R = _rotation(q)
    return np.array([
        np.arctan2(R[2, 1], R[2, 2]),
        np.arcsin(np.clip(-R[2, 0], -1, 1)),
        np.arctan2(R[1, 0], R[0, 0])])


def _style_scene(ax):
    ax.set_facecolor(PANEL)
    ax.set(xlabel="World X [m]", ylabel="World Y [m]",
           zlabel="World Z [m]")
    ax.tick_params(colors=MUTED, labelsize=8, pad=2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_color(MUTED)
        axis.set_pane_color((.07,.13,.18,.75))
        axis.line.set_color("#547080")
        axis._axinfo["grid"]["color"] = (.32,.43,.51,.28)
        axis.set_major_locator(MaxNLocator(nbins=4))
        axis.get_major_formatter().set_useOffset(False)
    ax.set_box_aspect((1,1,1), zoom=1.12)
    ax.view_init(elev=22, azim=-57)


def _line3(artist, xyz):
    artist.set_data_3d(xyz[:,0], xyz[:,1], xyz[:,2])


def _clip_track(path, low, high):
    """Clip line segments to the camera cube."""
    path = np.asarray(path)
    if len(path) < 2:
        if len(path) and np.all((path[0] >= low) & (path[0] <= high)):
            return path
        return np.empty((0,3))
    a, d = path[:-1], np.diff(path, axis=0)
    enter, leave = np.zeros(len(a)), np.ones(len(a))
    valid = np.ones(len(a), dtype=bool)
    for j in range(3):
        fixed = np.abs(d[:,j]) < 1e-14
        valid &= ~(fixed & ((a[:,j] < low[j]) | (a[:,j] > high[j])))
        movable = ~fixed
        u = np.zeros(len(a)); v = np.ones(len(a))
        u[movable] = (low[j]-a[movable,j])/d[movable,j]
        v[movable] = (high[j]-a[movable,j])/d[movable,j]
        enter = np.maximum(enter, np.minimum(u,v))
        leave = np.minimum(leave, np.maximum(u,v))
    valid &= enter <= leave
    result = np.full((np.sum(valid), 3, 3), np.nan)
    result[:,0] = a[valid]+enter[valid,None]*d[valid]
    result[:,1] = a[valid]+leave[valid,None]*d[valid]
    return result.reshape(-1,3)


def visualize_trajectory(time, states, length, radius=None, *,
                         mass_kg=None, inertia_history=None,
                         follow_vehicle=True, show=True, save_path=None, target=None):
    """Display already-computed rigid-body states, without changing dynamics.

    State convention: local position, local velocity, Body->World quaternion,
    body rates. An optional 14th state stores mass.
    """
    t, y = np.asarray(time, float), np.asarray(states, float)
    if t.ndim != 1 or y.shape not in ((len(t),13),(len(t),14),(len(t),17)) or len(t)<1:
        raise ValueError("Expected time (N,) and states (N,13) or (N,14/17).")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(t)):
        raise ValueError("State history must be finite.")
    if np.any(np.diff(t)<=0) or not np.isfinite(length) or length<=0:
        raise ValueError("Use increasing time and positive finite length.")
    if np.any(np.linalg.norm(y[:,6:10],axis=1)==0):
        raise ValueError("Zero quaternion in state history.")
    L = float(length)
    N = len(t)
    p = y[:,:3]
    speed = np.linalg.norm(y[:,3:6],axis=1)
    masses = y[:,13] if y.shape[1]==14 else (
        np.full(N,float(mass_kg)) if mass_kg is not None else None)
    if masses is not None and (not np.all(np.isfinite(masses)) or np.any(masses<=0)):
        raise ValueError("Mass must be positive and finite.")
    inertia = None if inertia_history is None else np.asarray(inertia_history, float)
    if inertia is not None:
        if inertia.shape==(3,3):
            inertia = np.broadcast_to(inertia,(N,3,3))
        if inertia.shape!=(N,3,3) or not np.all(np.isfinite(inertia)):
            raise ValueError("Inertia must have shape (3,3) or (N,3,3).")

    fig = plt.figure(figsize=(14,9.3), facecolor=BG)
    fig.text(.055,.94,"RAFA-SIM", color=WHITE, fontsize=23, weight="bold")
    fig.text(.055,.906,"Cylindrical quadrotor  /  Local Cartesian frame  /  Drag to orbit",
             color=MUTED,fontsize=11)
    mode_text = fig.text(.69,.94,"",color=ACCENT,fontsize=10,weight="bold",ha="right")

    ax = fig.add_axes([.035,.205,.66,.665],projection="3d")
    _style_scene(ax)
    # Sliders trigger a draw before the first trajectory frame.
    ax.set(xlim=(-L,L), ylim=(-L,L), zlim=(-L,L))
    trail, = ax.plot([],[],[],color=ACCENT,lw=2.3)
    future, = ax.plot([],[],[],color="#4d8587",lw=1.1,alpha=.55)
    faces, colors = airframe_mesh(length, radius or .2*length)
    # Pad mixed polygon sizes with repeated vertices for Matplotlib projection.
    size = max(map(len, faces))
    faces = np.stack([np.pad(f, ((0, size-len(f)), (0, 0)), mode='edge') for f in faces])
    mesh = Poly3DCollection(faces, facecolors=colors, edgecolors="none")
    ax.add_collection3d(mesh, autolim=False)
    ax.view_init(elev=14, azim=-68)
    world_lines = [ax.plot([],[],[],color=c,lw=1.6,ls="--")[0]
                   for c in WORLD_COLORS]
    body_lines = [ax.plot([],[],[],color=c,lw=2.1)[0] for c in BODY_COLORS]
    labels_w = [ax.text(0,0,0,l,c=c,fontsize=9,weight="bold")
                for l,c in zip(("X","Y","Z"),WORLD_COLORS)]
    labels_b = [ax.text(0,0,0,l,c=c,fontsize=9,weight="bold")
                for l,c in zip(("+X_B","+Y_B","+Z_B"),BODY_COLORS)]

    pad, = ax.plot([],[],[],color="#90abbf",lw=1.5)
    if target is not None:
        target = np.broadcast_to(np.asarray(target,float), p.shape)
    target_line, = ax.plot([],[],[],color="#ffbc57",ls="--",lw=1.7)
    readout = fig.text(.055,.026,"",color="#ffbc57",fontsize=9)
    beacon, = ax.plot([],[],[],marker="*",markersize=13,color="#ffbc57",ls="none")
    ring = np.linspace(0,2*np.pi,64)
    launch = np.column_stack((p[0,0]+.31*np.cos(ring),p[0,1]+.31*np.sin(ring),np.zeros_like(ring)))

    def panel(rect):
        obj = fig.add_axes(rect,facecolor=PANEL)
        obj.set_xticks([]); obj.set_yticks([])
        for spine in obj.spines.values(): spine.set_visible(False)
        return obj

    state_panel = panel([.71,.568,.265,.302])
    state_panel.text(.06,.93,"STATE",color=MUTED,fontsize=10,weight="bold",va="top")
    clock = state_panel.text(.94,.94,"",color=WHITE,fontsize=20,weight="bold",
                             ha="right",va="top")
    telemetry = state_panel.text(.06,.76,"",color=WHITE,fontsize=10,
                                 family="monospace",linespacing=1.35,va="top")
    state_panel.plot([.06,.94],[.20,.20],color="#34505e",lw=.8,
                     transform=state_panel.transAxes)
    state_panel.text(.06,.10,"Dashed: world  ·  Solid: body",
                     color=MUTED,fontsize=9,va="center")
    state_panel.set(xlim=(0,1),ylim=(0,1))

    chart_panel = panel([.71,.345,.265,.208])
    chart_panel.text(.06,.94,"SPEED HISTORY",color=MUTED,fontsize=9,weight="bold",va="top")
    speed_value = chart_panel.text(.94,.94,"",color=WHITE,fontsize=15,
                                   weight="bold",ha="right",va="top")
    chart_ax = fig.add_axes([.76,.385,.196,.112],facecolor=PANEL)
    chart_ax.plot(t,speed,color=ACCENT,lw=1.8)
    cursor = chart_ax.axvline(t[0],color=MUTED,lw=.8,ls="--")
    marker, = chart_ax.plot([t[0]],[speed[0]],"o",color=ACCENT,
                            markeredgecolor=WHITE,ms=5)
    chart_ax.set_ylabel("m/s",color=MUTED,fontsize=8)
    chart_ax.set_xlabel("Time [s]",color=MUTED,fontsize=8,labelpad=1)
    chart_ax.tick_params(colors=MUTED,labelsize=8,length=2)
    chart_ax.xaxis.set_major_locator(MaxNLocator(4))
    chart_ax.yaxis.set_major_locator(MaxNLocator(3))
    chart_ax.grid(alpha=.22,color=MUTED,lw=.5)
    for side in chart_ax.spines: chart_ax.spines[side].set_color("#547080")
    if N==1: chart_ax.set_xlim(t[0]-.5,t[0]+.5)

    mass_panel = panel([.71,.205,.265,.126])
    mass_panel.text(.06,.91,"MASS & INERTIA",color=MUTED,fontsize=9,weight="bold",va="top")
    mass_label = mass_panel.text(.94,.94,"",color=WHITE,fontsize=13,weight="bold",
                                ha="right",va="top")
    inertia_label = mass_panel.text(.06,.66,"",color=WHITE,fontsize=9,family="monospace",
                                   linespacing=1.23,va="top")
    fig.text(.49,.026,"Ring = launch pad    /    Star = target    /    Click an analysis plot to seek",
             color=MUTED,fontsize=8)

    time_ax = fig.add_axes([.13,.106,.57,.028],facecolor=PANEL)
    slider = Slider(time_ax,"Time step",0,max(1,N-1),valinit=0,valstep=1,color=ACCENT)
    slider.label.set_color(WHITE); slider.valtext.set_visible(False)
    zoom_ax = fig.add_axes([.13,.060,.42,.024],facecolor=PANEL)
    zoom = Slider(zoom_ax,"View width",1.8,12,valinit=1.9,valstep=.1,
                  valfmt="%.1f × L",color="#7998a8")
    zoom.label.set_color(WHITE); zoom.valtext.set_color(MUTED)
    play_ax = fig.add_axes([.79,.101,.17,.036])
    mode_ax = fig.add_axes([.79,.051,.17,.036])
    play = Button(play_ax,"Play",color=PANEL,hovercolor="#29485b")
    mode = Button(mode_ax,"Overview" if follow_vehicle else "Follow",
                  color=PANEL,hovercolor="#29485b")
    for btn in (play,mode): btn.label.set_color(WHITE)
    follow, playing = [bool(follow_vehicle)], [False]
    timer = fig.canvas.new_timer(interval=40)
    bounds = p if target is None else np.vstack((p,target))
    overview_center = (bounds.min(axis=0)+bounds.max(axis=0))/2
    overview_span = max(float(np.max(np.ptp(bounds,axis=0)))*1.25,2.4*L)

    def update(value):
        k=min(max(int(value),0),N-1)
        pos=p[k]; R=_rotation(y[k,6:10])
        width=float(zoom.val)*L if follow[0] else overview_span
        center=pos if follow[0] else overview_center
        low, high = center-width/2, center+width/2
        ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),zlim=(low[2],high[2]))
        mesh.set_verts(pos + L*(faces @ R.T))
        _line3(pad,_clip_track(launch,low,high))
        if target is not None:
            point = target[k]
            _line3(target_line,_clip_track(target,low,high))
            _line3(beacon,_clip_track(target[k:k+1],low,high))
            readout.set_text(f"Target XYZ  {point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f} m     |     Separation  {np.linalg.norm(point-pos):.3f} m")
        _line3(trail,_clip_track(p[:k+1],low,high))
        _line3(future,_clip_track(p[k:],low,high))
        for j in range(3):
            wend=pos+.42*L*np.eye(3)[:,j]
            bend=pos+.68*L*R[:,j]
            _line3(world_lines[j],np.vstack((pos,wend)))
            _line3(body_lines[j],np.vstack((pos,bend)))
            labels_w[j].set_position_3d(tuple(wend))
            labels_b[j].set_position_3d(tuple(bend))
        angles=np.rad2deg(_euler(y[k,6:10]))
        w=y[k,10:13]
        clock.set_text(f"{t[k]:.3f} s")
        telemetry.set_text(
            f"X {pos[0]:10.3f} m\nY {pos[1]:10.3f} m\nZ {pos[2]:10.3f} m\n"
            f"Roll  {angles[0]:+7.2f}°   Pitch {angles[1]:+7.2f}°\n"
            f"Yaw   {angles[2]:+7.2f}°\n"
            f"p {w[0]:+.3f}  q {w[1]:+.3f}  r {w[2]:+.3f}\n"
            "Body rates [rad/s]")
        speed_value.set_text(f"{speed[k]:.2f} m/s")
        cursor.set_xdata([t[k],t[k]])
        marker.set_data([t[k]],[speed[k]])
        mass_label.set_text(f"{masses[k]:.3f} kg" if masses is not None else "—")
        inertia_label.set_text("\n".join(
            "[ "+"  ".join(f"{e: .4f}" for e in row)+" ]" for row in inertia[k])
            if inertia is not None else "Inertia not supplied.")
        mode_text.set_text("FOLLOW CAMERA" if follow[0] else "TRAJECTORY OVERVIEW")
        fig.canvas.draw_idle()

    def toggle_camera(_event):
        follow[0]=not follow[0]
        mode.label.set_text("Overview" if follow[0] else "Follow")
        zoom.set_active(follow[0])
        update(slider.val)

    def stop():
        playing[0]=False
        timer.stop()
        play.label.set_text("Play")
        fig.canvas.draw_idle()

    def step():
        if not playing[0]: return
        k=int(slider.val)
        if k>=N-1: stop(); return
        slider.set_val(min(k+max(1,int(np.ceil((N-1)/350))),N-1))

    def toggle_play(_event):
        if N<=1: return
        if playing[0]: stop(); return
        if slider.val>=N-1: slider.set_val(0)
        playing[0]=True
        play.label.set_text("Pause")
        timer.start()
        fig.canvas.draw_idle()

    slider.on_changed(update)
    zoom.on_changed(lambda _value: update(slider.val))
    mode.on_clicked(toggle_camera)
    play.on_clicked(toggle_play)
    timer.add_callback(step)
    fig.canvas.mpl_connect("close_event",lambda _event: stop())
    zoom.set_active(follow[0])
    update(0)
    # Keep controls alive even when caller does not capture the return value.
    controls = {"time":slider,"zoom":zoom,"play":play,"mode":mode,"timer":timer}
    fig._rafa_controls = controls
    if save_path is not None: fig.savefig(save_path,dpi=150,facecolor=BG)
    if show: fig.show()
    return fig, controls


def plot_results(time, states, inertia, save_path=None):
    """Companion diagnostic plots, compatible with the rigid-body dynamics loop."""
    t, y = np.asarray(time), np.asarray(states)
    omega=y[:,10:13]
    angles=np.rad2deg(np.array([_euler(q) for q in y[:,6:10]]))
    energy=.5*np.einsum("ni,ij,nj->n",omega,np.asarray(inertia),omega)
    qnorm=np.linalg.norm(y[:,6:10],axis=1)
    fig, axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    fig.suptitle("Rafa-Sim | Quadrotor flight",fontsize=16,weight="bold")
    for ax, values, names, title, unit in [
        (axes[0,0],y[:,:3],["X","Y","Z"],"Position","m"),
        (axes[0,1],y[:,3:6],["X","Y","Z"],"Velocity","m/s"),
        (axes[0,2],angles,["Roll","Pitch","Yaw"],"Euler angles","deg"),
        (axes[1,0],omega,["p","q","r"],"Body rates","rad/s")]:
        for j,name in enumerate(names): ax.plot(t,values[:,j],label=name)
        ax.set(title=title,ylabel=f"[{unit}]")
        ax.legend()
    if y.shape[1] == 17:
        axes[1,1].plot(t,y[:,13:17])
        axes[1,1].legend(["1","2","3","4"])
        axes[1,1].set(title="Rotor speeds",ylabel="[rad/s]")
    else:
        axes[1,1].plot(t,energy)
        axes[1,1].set(title="Rotational energy",ylabel="[J]")
    axes[1,2].plot(t,qnorm-1)
    axes[1,2].set(title="Quaternion norm error",ylabel="Norm - 1")
    for ax in axes.flat:
        ax.set_xlabel("Time [s]"); ax.grid(alpha=.25)
    if save_path is not None: fig.savefig(save_path,dpi=160)
    return fig


if __name__ == "__main__":
    # A synthetic rigid-body history for previewing the renderer alone.
    t=np.linspace(0,.5,101)
    states=np.zeros((len(t),13))
    states[:,2]=2-.5*9.80665*t*t
    states[:,5]=-9.80665*t
    states[:,6]=np.cos(.2*t)
    states[:,7]=np.sin(.2*t)
    states[:,10]=.4
    visualize_trajectory(t,states,.4,.08,mass_kg=1.,
                         inertia_history=np.diag([.0032,.014933,.014933]),
                         show=False)
    plt.show()


