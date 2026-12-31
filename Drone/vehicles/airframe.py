"""Viewer geometry in metres, returned in units of body length."""
import numpy as np
from Drone import config_Rafa as cfg


def airframe_mesh(length, radius):
    faces, colors = [], []

    def add(vertices, color):
        faces.append(np.asarray(vertices) / length)
        colors.append(color)

    def shell(center, profile, tint, count=12):
        # Revolve a sequence of (height, radius) pairs about local Z.
        angle = np.arange(count)*2*np.pi/count
        circle = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(count)))
        rings = [center + r*circle + [0, 0, z] for z, r in profile]
        for lower, upper in zip(rings, rings[1:]):
            for i in range(count):
                shade = .73 + .27*np.cos(angle[i] + .6)
                add([lower[i-1], lower[i], upper[i], upper[i-1]], np.array(tint)*shade)
        add(rings[0], tint)
        add(rings[-1], tint)

    def beam(start, end, width, depth, color):
        direction = end-start
        side = np.cross(direction, [0., 0., 1.])
        side *= .5*width / np.linalg.norm(side)
        normal = np.cross(side, direction)
        normal *= .5*depth / np.linalg.norm(normal)
        corners = np.array([side+normal, side-normal, -side-normal, normal-side])
        a, b = start+corners, end+corners
        for i in range(4):
            add([a[i-1], a[i], b[i], b[i-1]], color)
        add(a, color)
        add(b, color)

    graphite = (.19, .24, .30)
    steel = (.34, .41, .47)
    profile = [(-.5,.65), (-.36,.65), (-.31,1), (.27,1),
               (.34,.95), (.41,.76), (.47,.43), (.5,.13)]
    shell(np.zeros(3), [(z*length, r*radius) for z,r in profile], graphite, 24)
    shell(np.zeros(3), [(.265*length, radius*1.01), (.28*length, radius*1.01)], steel, 24)
    for hub, sign in zip(cfg.hubs_m, cfg.yaw_sign):
        radial = hub * [1,1,0]
        radial /= np.linalg.norm(radial)
        root = np.array([0., 0., hub[2]])
        beam(root, hub, .031, .024, '#344453')
        shell(hub, [(-.032,.015), (-.014,.021), (.019,.021), (.027,.012)], steel)
        pivot = hub + [0,0,.03]
        blade = cfg.rotor_radius_m * radial
        beam(pivot-blade, pivot+blade, .014, .003, '#8496a7')
        shell(pivot, [(0,.009), (.011,.005)], (.1,.8,.69) if sign>0 else (.96,.63,.24), 8)
        knee = 1.57*radius*radial - [0,0,.435*length]
        foot = 1.65*radius*radial - [0,0,.555*length]
        beam(radius*.65*radial - [0,0,.34*length], knee, .012, .012, '#465566')
        beam(knee, foot, .01, .01, '#465566')
        shell(foot, [(-.004,.011), (.003,.011)], graphite, 8)
    return faces, colors
