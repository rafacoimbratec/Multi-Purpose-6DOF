"""Replay the solver at saved samples so diagnostics use the flight equations."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from Drone import config_Rafa as cfg
from Drone.physics.dynamics_loop import dynamics
from Drone.physics.rigid_body import quaternion_to_euler

COLORS = ['#35dfc2', '#ffbc57', '#82adff', '#e599fa']
TEXT = '#e4eef5'
MUTED = '#abc1d0'


def telemetry(t, states):
    rows = []
    for seconds, state in zip(t, states):
        row = {}
        derivative = dynamics(seconds, state, row)
        row.update(accel=derivative[3:6], angular=derivative[10:13])
        rows.append(row)
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def dashboard(t, states, folder, target=None):
    data = telemetry(t, states)
    actual = data['actual']
    angles = np.degrees([quaternion_to_euler(q) for q in states[:,6:10]])
    pages = {}
    if 'goal' in data:
        goal = data['goal']
        error = goal-states[:,:3]
        r = data['desired']
        desired = np.degrees(np.column_stack((
            np.arctan2(r[:,2,1], r[:,2,2]), np.arcsin(np.clip(-r[:,2,0],-1,1)),
            np.arctan2(r[:,1,0], r[:,0,0]))))
        attitude_error = (desired-angles+180)%360-180
        tracking = []
        for i, axis in enumerate('XYZ'):
            tracking.append((axis+' position · m', states[:,i], axis, goal[:,i]))
        for i, name in enumerate(['Roll','Pitch','Yaw']):
            tracking.append((name+' · deg', angles[:,i], [name], desired[:,i]))
        norm = np.linalg.norm(error,axis=1)
        tracking.extend([
            ('Position error · m', error, 'XYZ'),
            ('Euler error · deg', attitude_error, ['Roll','Pitch','Yaw']),
            ('Distance to reference · m', norm, ['3D'])])
        pages['Tracking'] = tracking
        print(f"Tracking error | RMS {np.sqrt(np.mean(norm**2)):.3f} m | peak {norm.max():.3f} m | final {norm[-1]*1000:.2f} mm")
    if target is None:
        from Drone.targets import history
        target = history(t)
    position, velocity, _ = target
    offset = position-states[:,:3]
    distance = np.linalg.norm(offset, axis=1)
    mismatch = np.linalg.norm(velocity-states[:,3:6], axis=1)
    join = cfg.transfer_s + (cfg.spool_s+cfg.climb_s if cfg.ground_start else 0.) if cfg.auto_control else 0.
    after = t >= join
    summary = "Transfer incomplete"
    if after.any():
        rms = np.sqrt(np.mean(distance[after]**2))
        summary = f"After {join:g} s   /   RMS {rms:.3f} m   /   Peak {distance[after].max():.3f} m   /   Final {distance[-1]:.3f} m"
    print("Target", cfg.target_mode, summary)
    pages['Target'] = [
        (axis+' position · m', states[:,i], axis, position[:,i]) for i,axis in enumerate('XYZ')
    ] + [
        (axis+' velocity · m/s', states[:,3+i], axis, velocity[:,i]) for i,axis in enumerate('XYZ')
    ] + [
        ('Target − drone · m', offset, 'XYZ'),
        ('Separation · m', distance, ['Range']),
        ('Relative speed · m/s', mismatch, ['Speed'])]
    motors = [(f'Rotor {i+1} · rad/s', states[:,13+i], [str(i+1)], data['command'][:,i]) for i in range(4)]
    for i, label in enumerate(['Thrust · N','Roll torque · N m','Pitch torque · N m','Yaw torque · N m']):
        requested = data['requested'][:,i] if 'requested' in data else None
        motors.append((label, actual[:,i], [label], requested))
    motors.append(('Motor speed limit used · %', 100*data['command'].max(axis=1)/cfg.max_speed, ['Peak command']))
    pages['Actuators'] = motors
    pages['Dynamics'] = [
        ('World velocity · m/s', states[:,3:6], 'XYZ',data.get('velocity')),
        ('World acceleration · m/s²', data['accel'], 'XYZ',data.get('feedforward')),
        ('Ground clearance · m', states[:,2]-cfg.gear_height, ['Level gear']),
        ('Body rates · rad/s', states[:,10:13], 'pqr'),
        ('Angular acceleration · rad/s²', data['angular'], 'pqr'),
        ('Total body moment · N m', actual[:,1:]+data['aero_moment'], 'XYZ'),
        ('Vertical support · N', data['support'], ['Ground']),
        ('Kinetic energy · J', .5*cfg.mass_kg*np.sum(states[:,3:6]**2,axis=1), ['Translation']),
        ('Quaternion norm − 1', np.linalg.norm(states[:,6:10],axis=1)-1, ['Error'])]
    alpha, re, ca, cn, cd, cl = data['coeff'].T
    pressure = .5*cfg.density*data['airspeed']**2
    area = np.pi*cfg.body_radius_m**2
    pages['Aerodynamics'] = [
        ('CP airspeed · m/s', data['airspeed'], ['Air']),
        ('Incidence from +Z · deg', np.degrees(alpha), ['Incidence']),
        ('Reynolds number · diameter', re, ['Re']),
        ('Body coefficients', np.c_[ca,cn], ['CA','CN']),
        ('Wind coefficients', np.c_[cd,cl], ['CD','CL']),
        ('Dynamic pressure · Pa', pressure, ['Pressure']),
        ('Wind-axis forces · N', (pressure*area)[:,None]*np.c_[cd,cl], ['Drag','Signed lift']),
        ('Body aero force · N', data['aero'], 'XYZ'),
        ('Body aero moment · N m', data['aero_moment'], 'XYZ')]

    fig, grid = plt.subplots(3,3,figsize=(14,9),sharex=True,facecolor='#101923')
    fig.canvas.manager.set_window_title('Rafa-Sim | Flight analysis')
    fig.subplots_adjust(left=.07,right=.98,bottom=.09,top=.84,hspace=.41,wspace=.25)
    fig.text(.05,.94,'FLIGHT ANALYSIS',color=TEXT,weight='bold',size=16)
    clock = fig.text(.94,.94,'',color=COLORS[0],ha='right',size=14)
    subtitle = fig.text(.05,.885,'',color=MUTED,size=10)
    markers, buttons = [], {}
    current = [0]

    def seek(index):
        current[0] = int(index)
        seconds = t[current[0]]
        clock.set_text(f'{seconds:.3f} s')
        for line in markers:
            line.set_xdata([seconds]*2)
        fig.canvas.draw_idle()

    def select(name, export=False):
        markers.clear()
        for key, button in buttons.items():
            button.color = '#23665e' if key==name else '#1b3041'
            button.ax.set_facecolor(button.color)
        subtitle.set_text({
            'Target':f'{cfg.target_mode}   /   Solid drone, dashed target   /   {summary}',
            'Tracking':'Solid actual   /   Dashed reference   /   Error = reference − actual',
            'Actuators':'Solid delivered   /   Dashed requested   /   Motor commands include speed limits',
            'Dynamics':'Dashed velocity and acceleration references   /   World Z up   /   Clearance assumes level landing gear',
            'Aerodynamics':'Frontal reference area   /   Signed lift toward projected body +Z   /   Illustrative coefficients'
        }[name])
        for i, (ax, spec) in enumerate(zip(grid.flat,pages[name])):
            title, values, names, *ref = spec
            ax.clear()
            ax.set_facecolor('#162633')
            ax.set_title(title,loc='left',color=TEXT,size=10,weight='bold')
            ax.tick_params(colors=MUTED,labelsize=8)
            ax.yaxis.offsetText.set_color(MUTED)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(color='#365264',alpha=.45)
            ax.set_xlim(t[0],t[-1])
            if i>=6:
                ax.set_xlabel('Time (s)',color=MUTED,size=9)
            if ref and ref[0] is not None:
                for j, trace in enumerate(ref[0].reshape(len(t),-1).T):
                    color = COLORS[1] if ref[0].ndim==1 else COLORS[j]
                    ax.plot(t,trace,'--',color=color,lw=1.6,alpha=.85)
            for j, series in enumerate(values.reshape(len(t),-1).T):
                ax.plot(t,series,color=COLORS[j],label=names[j],lw=1.45)
            if values.ndim>1:
                ax.legend(ncol=3,fontsize=8,labelcolor=TEXT,facecolor='#162633',edgecolor='none')
            if name == 'Target' and 0 < join < t[-1]:
                ax.axvline(join,color=COLORS[3],ls=':',lw=1.3)
            markers.append(ax.axvline(t[current[0]],color=TEXT,lw=.8,alpha=.7,visible=not export))
        if export:
            fig.savefig(folder/(name.lower()+'.png'),dpi=125)
        fig.canvas.draw_idle()

    for i,name in enumerate(pages):
        button = Button(fig.add_axes([.265+i*.117,.925,.109,.047]),name,hovercolor='#286860')
        button.label.set_color(TEXT)
        button.on_clicked(lambda event,n=name: select(n))
        buttons[name] = button
    for name in pages:
        select(name,True)
    select(next(iter(pages)))
    seek(0)
    fig.analysis_controls = buttons, select, seek
    return fig, seek
