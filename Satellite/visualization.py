"""Interactive orbital and attitude viewer for Rafa-Sim.

Consumes *recorded passive orbital states* in the ECI convention used by
dynamics_loop.py. It does not generate a trajectory or command actuators.

Left: ECI orbit around a reference sphere.
Right: enlarged schematic spacecraft, drawn in its instantaneous LVLH frame.
Bottom: reference-sphere height and Body +Z boresight-to-nadir error.

Dependencies: numpy, matplotlib, orbital_frames.py.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from orbital_frames import body_to_lvlh_matrix, nadir_error_deg

BG = "#101923"
PANEL = "#152431"
WHITE = "#e7f0f7"
MUTED = "#91a9ba"
TEAL = "#5eead4"
AMBER = "#fbbf24"
LVLH = ("#fb7185", "#4ade80", "#60a5fa")
BODY = ("#fbbf24", "#c084fc", "#22d3ee")


def _line3(artist, points):
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    artist.set_data_3d(p[:, 0], p[:, 1], p[:, 2])


def _box_faces(center, size):
    c = np.array(center, dtype=float)
    a, b, d = np.asarray(size, dtype=float)/2
    v = c + np.array([
        [-a,-b,-d], [a,-b,-d], [a,b,-d], [-a,b,-d],
        [-a,-b,d], [a,-b,d], [a,b,d], [-a,b,d]
    ])
    ids = ((0,3,2,1), (4,5,6,7), (0,1,5,4),
           (1,2,6,5), (2,3,7,6), (3,0,4,7))
    return [v[list(k)] for k in ids]


def _spacecraft_mesh():
    """Normalized spacecraft schematic, not physical geometry or mass model."""
    faces, color = [], []
    def add_box(center, size, colors):
        faces.extend(_box_faces(center, size))
        color.extend([colors]*6 if isinstance(colors, str) else colors)

    # Central spacecraft bus, optical-side +Z identifiable by pale top face.
    add_box([0,0,0], [0.86,0.70,0.82],
            ["#5d6e77","#d9e8ea","#9eafb8","#c7d5da","#899da9","#b8cad0"])
    add_box([0,0,0.435], [0.47,0.39,0.055], "#607986")
    add_box([0,0,0.473], [0.22,0.20,0.045], "#182d3b")

    # A pair of symmetric illustrative solar-array panels on Body +/-X.
    # These are purely geometry for the viewer, not Sun-pointing hardware.
    for sign in (-1, 1):
        add_box([sign*0.52,0,0], [0.20,0.12,0.105], "#899da9")
        add_box([sign*1.14,0,0], [1.01,0.73,0.07], "#8194a0")
        for u in range(5):
            for j in range(3):
                x = sign*(0.684 + (u+0.5)*0.181)
                y = -0.33 + (j+0.5)*0.22
                cells = ["#174775","#246b9c","#245780","#1f527d","#1b426b"]
                add_box([x,y,0.044], [0.173,0.211,0.012], cells[(u+j)%5])
                add_box([x,y,-0.044], [0.173,0.211,0.012], "#214c73")
    return faces, color


def _fixed_triad(ax, origin, R, length, names, colors, dashed=False):
    for name, vec, c in zip(names, R.T, colors):
        endpoint = origin + length*vec
        ax.quiver(*origin, *(length*vec), color=c, lw=1.5,
                  arrow_length_ratio=0.12,
                  linestyle="--" if dashed else "-")
        ax.text(*endpoint, name, color=c, fontsize=9, weight="bold")


def _earth_sphere(ax, R_km):
    """Spherical reference Earth: not a geographic terrain or texture."""
    lam = np.linspace(-np.pi, np.pi, 96)
    phi = np.linspace(-np.pi/2, np.pi/2, 48)
    L, P = np.meshgrid(lam, phi)
    x = R_km*np.cos(P)*np.cos(L)
    y = R_km*np.cos(P)*np.sin(L)
    z = R_km*np.sin(P)
    ax.plot_surface(x, y, z, color="#1e6d98", alpha=.83,
                    linewidth=0, antialiased=True, shade=True,
                    rcount=48, ccount=96, zorder=1)
    for latitude in np.deg2rad(np.arange(-60,61,30)):
        ax.plot(1.002*R_km*np.cos(latitude)*np.cos(lam),
                1.002*R_km*np.cos(latitude)*np.sin(lam),
                np.full_like(lam, 1.002*R_km*np.sin(latitude)),
                color="#a6d9eb", alpha=.33, lw=.65, zorder=2)
    for longitude in np.deg2rad(np.arange(0,360,45)):
        ax.plot(1.002*R_km*np.cos(phi)*np.cos(longitude),
                1.002*R_km*np.cos(phi)*np.sin(longitude),
                1.002*R_km*np.sin(phi),
                color="#a6d9eb", alpha=.33, lw=.65, zorder=2)


def _style_plot(ax, y_label):
    ax.set_facecolor(PANEL)
    ax.set_xlabel("Elapsed time [min]", fontsize=9, color=MUTED, labelpad=3)
    ax.set_ylabel(y_label, fontsize=9, color=MUTED, labelpad=4)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.grid(color="#748b9a", alpha=.20, linewidth=.6)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    for side in ("left","bottom"):
        ax.spines[side].set_color("#547080")


def visualize_trajectory(time, states, *, earth_radius_m=6378137.0,
                         mu=3.986004418e14, inertia_kg_m2=None,
                         show=True, save_path=None, initial_index=0):
    """Return (figure, time-slider), with both views synchronized.

    Height is ||r|| - earth_radius_m (reference sphere, not WGS84 geodetic
    altitude). Nadir error is Body +Z versus the inward radial direction;
    it is a pointing-only metric, not a full three-axis attitude error.

    The orbital marker has no physical scale. The spacecraft on the right
    is an enlarged schematic. Solar panels are visual geometry only.
    """
    t = np.asarray(time, dtype=float)
    y = np.asarray(states, dtype=float)
    if (t.ndim != 1 or y.ndim != 2 or not len(t)
            or y.shape[0] != len(t) or y.shape[1] not in (13,14)):
        raise ValueError("Expected time (N,) and states (N,13) or (N,14).")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError("Time and states must be finite.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Time must be strictly increasing.")
    if not np.all(np.isfinite([earth_radius_m,mu])) or min(earth_radius_m,mu) <= 0:
        raise ValueError("Earth radius and gravitational parameter must be positive.")
    if np.any(np.linalg.norm(y[:,6:10],axis=1) <= 0):
        raise ValueError("Quaternions must have nonzero norm.")
    if y.shape[1] == 14 and np.any(y[:,13] <= 0):
        raise ValueError("Mass must be positive.")

    r = y[:,:3]
    v = y[:,3:6]
    rk = r/1000
    radius = np.linalg.norm(r,axis=1)
    if np.any(radius <= 0) or np.any(np.linalg.norm(np.cross(r,v),axis=1) <= 0):
        raise ValueError("LVLH requires nonzero radius and orbital angular momentum.")
    altitude = (radius-earth_radius_m)/1000
    speed = np.linalg.norm(v,axis=1)/1000
    nadir = np.array([nadir_error_deg(q,p) for q,p in zip(y[:,6:10],r)])
    tm = t/60.0
    N = len(t)
    k0 = int(np.clip(initial_index,0,N-1))

    fig = plt.figure(figsize=(15,9.25), facecolor=BG)
    fig.text(.045,.951,"RAFA-SIM  /  ORBITAL",fontsize=21,color=WHITE,
             weight="bold",va="top")
    fig.text(.045,.909,"Passive spacecraft propagation   ·   ECI orbit and LVLH attitude",
             fontsize=10,color=MUTED,va="top")

    # Live summary, placed above the plots.
    metric_specs = [
        (.045,"ELAPSED TIME"),(.245,"HEIGHT / REFERENCE SPHERE"),
        (.47,"INERTIAL SPEED"),(.655,"NADIR ERROR"),(.845,"MASS")
    ]
    metrics = []
    for x,label in metric_specs:
        fig.text(x,.875,label,fontsize=8,color=MUTED,weight="bold",va="top")
        metrics.append(fig.text(x,.852,"",fontsize=16,color=WHITE,
                                weight="bold",va="top"))
    metrics[3].set_color(AMBER)

    orbit = fig.add_axes([.035,.365,.47,.43],projection="3d",computed_zorder=False)
    attitude = fig.add_axes([.515,.365,.45,.43],projection="3d")
    for a in (orbit,attitude):
        a.set_facecolor(PANEL)
        a.set_axis_off()
        a.set_box_aspect((1,1,1),zoom=1.15)
    orbit.set_title("ORBIT / EARTH-CENTERED INERTIAL",loc="center",
                    fontsize=11,color=WHITE,weight="bold",pad=6)
    attitude.set_title("SPACECRAFT / LOCAL ORBITAL FRAME",loc="center",
                       fontsize=11,color=WHITE,weight="bold",pad=6)

    R_km = earth_radius_m/1000.0
    _earth_sphere(orbit,R_km)
    # Both trajectory and axes deliberately overlay the reference sphere.
    _fixed_triad(orbit,np.zeros(3),np.eye(3),1.25*R_km,
                 ("X_I","Y_I","Z_I"),LVLH)
    step = max(1,int(np.ceil(N/3000)))
    orbit.plot(*rk[::step].T,lw=1.4,color="#4e8794",alpha=.7,zorder=3)
    trail, = orbit.plot([],[],[],lw=2.0,color=TEAL,zorder=4)
    marker, = orbit.plot([],[],[],marker="o",ms=7,linestyle="none",
                         markerfacecolor=AMBER,markeredgecolor=WHITE,zorder=6)
    radial, = orbit.plot([],[],[],lw=1.2,linestyle="--",color=AMBER,zorder=5)
    limit = max(1.38*R_km,1.16*np.max(radius)/1000)
    orbit.set(xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit))
    orbit.view_init(elev=25,azim=-57)
    orbit.text2D(.025,.025,"Reference sphere · amber marker = spacecraft",
                 transform=orbit.transAxes,color=MUTED,fontsize=8)

    # Coordinate axes in the close-up: LVLH fixed, Body rotates.
    attitude.set(xlim=(-2.2,2.2),ylim=(-2.2,2.2),zlim=(-2.2,2.2))
    attitude.set_box_aspect((1,1,1),zoom=1.27)
    attitude.view_init(elev=20,azim=-53)
    faces, colors = _spacecraft_mesh()
    spacecraft = Poly3DCollection(faces,facecolors=colors,edgecolors="none",
                                   alpha=1.0)
    attitude.add_collection3d(spacecraft)
    _fixed_triad(attitude,np.zeros(3),np.eye(3),1.42,
                 ("X_L","Y_L","Z_L"),LVLH,dashed=True)
    b_lines = [attitude.plot([],[],[],color=c,lw=2.0)[0] for c in BODY]
    b_labels = [attitude.text(0,0,0,n,color=c,fontsize=9,weight="bold")
                for n,c in zip(("X_B","Y_B","Z_B"),BODY)]
    attitude.text2D(.025,.025,"Solid: Body   ·   Dashed: LVLH   ·   +Z_L = nadir",
                   transform=attitude.transAxes,color=MUTED,fontsize=8)

    # Two synchronized diagnostic charts.
    alt_ax = fig.add_axes([.09,.155,.39,.155])
    nadir_ax = fig.add_axes([.565,.155,.39,.155])
    _style_plot(alt_ax,"Height [km]")
    _style_plot(nadir_ax,"Pointing error [deg]")
    alt_ax.set_title("ORBITAL HEIGHT",loc="left",fontsize=10,color=WHITE,
                     weight="bold",pad=6)
    nadir_ax.set_title("NADIR POINTING ERROR",loc="left",fontsize=10,color=WHITE,
                       weight="bold",pad=6)
    alt_ax.plot(tm,altitude,color=TEAL,lw=1.7)
    nadir_ax.plot(tm,nadir,color=AMBER,lw=1.7)
    nadir_ax.set_ylim(-5,185)
    if np.ptp(altitude) < .02:
        mid = float(np.mean(altitude))
        alt_ax.set_ylim(mid-.1,mid+.1)
    for a in (alt_ax,nadir_ax):
        if N == 1:
            a.set_xlim(tm[0]-.01,tm[0]+.01)
    alt_cursor = alt_ax.axvline(tm[k0],color=MUTED,ls="--",lw=.8)
    nadir_cursor = nadir_ax.axvline(tm[k0],color=MUTED,ls="--",lw=.8)
    alt_marker, = alt_ax.plot([tm[k0]],[altitude[k0]],"o",color=TEAL,ms=5)
    nadir_marker, = nadir_ax.plot([tm[k0]],[nadir[k0]],"o",color=AMBER,ms=5)

    # Timeline (not scaled to real-world wall-clock time).
    slider_ax = fig.add_axes([.12,.071,.72,.025],facecolor=PANEL)
    slider = Slider(slider_ax,"Time step",0,max(1,N-1),valinit=k0,
                    valstep=1,color=TEAL)
    slider.label.set_color(WHITE)
    slider.valtext.set_visible(False)
    play_ax = fig.add_axes([.865,.066,.09,.037])
    play = Button(play_ax,"Play",color=PANEL,hovercolor="#29485b")
    play.label.set_color(WHITE)

    rates = fig.text(.045,.049,"",fontsize=9,color=MUTED,family="monospace",va="center")
    footer = "Drag either 3D view to rotate it. Spacecraft geometry is illustrative."
    if inertia_kg_m2 is not None:
        I = np.asarray(inertia_kg_m2,dtype=float)
        if I.shape != (3,3) or not np.all(np.isfinite(I)):
            raise ValueError("inertia_kg_m2 must be a finite 3x3 matrix.")
        footer += "  Full inertia tensor is printed in the terminal."
    fig.text(.045,.027,footer,color=MUTED,fontsize=8)

    def update(value):
        k = min(int(value),N-1)
        p = rk[k]
        # Include the exact current position even when the path is decimated.
        old = rk[:k+1:step]
        if (k % step):
            old = np.vstack((old,p))
        _line3(trail,old)
        _line3(marker,np.array([p]))
        earth_point = R_km*p/np.linalg.norm(p)
        _line3(radial,np.vstack((p,earth_point)))

        R_b_l = body_to_lvlh_matrix(y[k,6:10],r[k],v[k])
        spacecraft.set_verts([face @ R_b_l.T for face in faces])
        for j in range(3):
            endpoint = 1.91*R_b_l[:,j]
            _line3(b_lines[j],np.vstack((np.zeros(3),endpoint)))
            b_labels[j].set_position_3d(tuple(endpoint))

        metrics[0].set_text(f"{tm[k]:.2f} min")
        metrics[1].set_text(f"{altitude[k]:.2f} km")
        metrics[2].set_text(f"{speed[k]:.3f} km/s")
        metrics[3].set_text(f"{nadir[k]:.2f}°")
        metrics[4].set_text(f"{y[k,13]:.2f} kg" if y.shape[1]==14 else "—")
        p_rate,q_rate,r_rate=y[k,10:13]
        rates.set_text(f"Body inertial rates [rad/s]   p {p_rate:+.5f}   "
                       f"q {q_rate:+.5f}   r {r_rate:+.5f}")
        alt_cursor.set_xdata([tm[k],tm[k]])
        nadir_cursor.set_xdata([tm[k],tm[k]])
        alt_marker.set_data([tm[k]],[altitude[k]])
        nadir_marker.set_data([tm[k]],[nadir[k]])
        fig.canvas.draw_idle()

    slider.on_changed(update)
    playing=[False]
    timer=fig.canvas.new_timer(interval=40)

    def stop():
        playing[0]=False
        timer.stop()
        play.label.set_text("Play")
        fig.canvas.draw_idle()

    def playback_step():
        if not playing[0]:
            return
        k=int(slider.val)
        if k>=N-1:
            stop()
        else:
            stride=max(1,int(np.ceil((N-1)/350)))
            slider.set_val(min(k+stride,N-1))

    def toggle_play(_event):
        if N<=1:
            return
        if playing[0]:
            stop()
        else:
            if slider.val>=N-1:
                slider.set_val(0)
            playing[0]=True
            play.label.set_text("Pause")
            timer.start()
            fig.canvas.draw_idle()

    timer.add_callback(playback_step)
    play.on_clicked(toggle_play)
    if N==1:
        slider.set_active(False)
        play.set_active(False)
    fig.canvas.mpl_connect("close_event",lambda _event: timer.stop())
    fig._rafa_widgets=(slider,play,timer)
    update(k0)

    if save_path is not None:
        fig.savefig(save_path,dpi=150,facecolor=BG)
    if show:
        plt.show()
    return fig,slider
