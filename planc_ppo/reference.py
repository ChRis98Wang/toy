"""Fixed-clock T1 references. Environment-local world coordinates in metres."""

import math

import torch


def swing(start, goal, elapsed, duration, height):
    """Degree-5 Bézier, zero endpoint velocity in XYZ, plus analytic velocity.

    The first three control points share the start XY and the last three
    share the goal XY. P2/P3 rise by 1.6*height, giving a unit mid-arc.
    """
    t = (elapsed / duration).clamp(0, 1)
    u = 1 - t
    progress = t**3 * (10 + t * (-15 + 6*t))
    dprogress = 30 * t.square() * u.square()
    z = torch.zeros_like(progress * height)
    arc = torch.stack((z, z, 16*height*t.square()*u.square()), -1)
    dz = torch.stack((z, z, 32*height*t*u*(1-2*t)), -1)
    return (torch.lerp(start, goal, progress[..., None]) + arc,
            ((goal - start)*dprogress[..., None] + dz) / duration[..., None])


def rotate(v, yaw):
    """Rotate one or more vectors per environment around world Z."""
    x, y, z = v.unbind(-1)
    angle = yaw.reshape(-1, *([1] * (x.ndim-1)))
    c, s = angle.cos(), angle.sin()
    return torch.stack((c*x - s*y, s*x + c*y, z), -1)


def radii(x):
    return x.new_tensor((.022, .022, .070, .070))


def axes(yaw):
    return torch.stack((-yaw.sin(), yaw.cos(), torch.zeros_like(yaw)), -1)


def kinematics(base, yaw, sole, *, jacobian=False):
    """Upright T1 IK at candidate instants, joint limits, collision frames.

    Input sole shape [B,...,4,3] is the cylinder centre minus nominal radius
    along Z. Match base singleton axes or provide a per-node base [...,3].
    Pitch includes the forefoot cylinder offset. Jacobians are computed at
    the point under each centre, excluding the two independent spin DOFs.
    """
    hip_body = sole.new_tensor([[.1734,.060,0], [.1734,-.060,0],
                                [-.1732,.057,0], [-.1732,-.057,0]])
    hip = base.unsqueeze(-2) + rotate(hip_body.expand_as(sole), yaw)
    rel = rotate(sole - hip, -yaw)
    x, y, z = rel.unbind(-1)
    z = z + radii(sole)
    lateral = sole.new_tensor((.10615,-.10615,.077065,-.077365))
    a = sole.new_tensor((.215,.215,.235,.235))
    b = sole.new_tensor((math.hypot(.021555,.21628),)*2 + (.245,.245))
    correction = sole.new_tensor((math.atan2(.021555,.21628),)*2 + (0.,0.))
    depth2 = y.square() + z.square() - lateral.square()
    depth = depth2.clamp_min(1e-12).sqrt()
    roll = torch.atan2(y, -z) - torch.atan2(lateral, depth)
    cos_knee = (x.square() + depth2 - a.square() - b.square()) / (2*a*b)
    knee = -torch.acos(cos_knee.clamp(-1, 1))
    pitch = torch.atan2(-x, depth) - torch.atan2(b * knee.sin(), a + b * knee.cos())
    knee = knee - correction
    limit = ((roll >= sole.new_tensor((-.43633,-.43633,-1.5359,-1.57202)))
             & (roll <= sole.new_tensor((.43633,.43633,1.5359,1.5359)))
             & (pitch >= sole.new_tensor((-1.1868,-1.1868,.034907,.034907)))
             & (pitch <= sole.new_tensor((4.3284,4.3284,3.1067,3.1067)))
             & (knee >= sole.new_tensor((-2.5831,-2.5831,-2.4958,-2.4958)))
             & (knee <= sole.new_tensor((2.5831,2.5831,-.20944,-.20944)))
             & (depth2 > 0) & (cos_knee.abs() <= 1))
    s, c, zero = roll.sin(), roll.cos(), torch.zeros_like(roll)
    axle = rotate(torch.stack((zero,c,s), -1), yaw)
    dy = sole.new_tensor((.10615,-.10615,.03365,-.03395))
    dist = a*pitch.cos()
    knee_pos = hip + rotate(torch.stack((-a*pitch.sin(), c*dy+s*dist, s*dy-c*dist), -1), yaw)
    if jacobian:
        roll_axis = rotate(torch.stack((torch.ones_like(zero),zero,zero), -1), yaw)
        J = torch.stack((torch.linalg.cross(roll_axis, sole-hip),
                         torch.linalg.cross(axle, sole-hip),
                         torch.linalg.cross(axle, sole-knee_pos)), -1)
        return limit, axle, J
    angle = pitch + knee
    down = rotate(torch.stack((-angle.sin(), s*angle.cos(), -c*angle.cos()), -1), yaw)
    return limit, axle, knee_pos, down
