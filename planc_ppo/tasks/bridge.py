"""Batched Isaac Lab / Newton MJWarp to T1 conventions, in SI units."""
import torch

from ..model import LEGS, MOTORS, WHEELS

FEET = tuple(f"{leg}_FOOT_Link" for leg in LEGS)
BODY_NAMES = FEET + ("BASELINK",) + tuple(name + "_Link" for name in MOTORS)
JOINT_NAMES = tuple(name + "_Joint" for name in MOTORS)
JOINT_NAMES = JOINT_NAMES[:9] + WHEELS[:1] + JOINT_NAMES[9:] + WHEELS[1:]


def rotation(quat):
    """Newton quaternions are xyzw, matrices map link-local vectors to world axes."""
    x, y, z, w = quat.unbind(-1)
    return torch.stack((1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
                        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
                        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)),
                       -1).unflatten(-1, (3, 3))


def centroidal(mass, inertia, R, pos, vel, spin):
    """Newton stores inertia about the CoM in the link frame, not principal/world axes."""
    total = mass.sum(1)
    c = (mass * pos).sum(1) / total
    linear = mass * vel[..., :3]
    v = linear.sum(1) / total
    local = R.transpose(-1, -2) @ vel[..., 3:, None]
    H = (R @ (inertia @ local)).squeeze(-1) + torch.linalg.cross(pos - c[:, None], linear)
    return torch.cat((c, v, H.sum(1), spin), -1)


def aggregate(origins, toy_count, shape_map, slot, count, a, b, pa, pb, force):
    """Read Newton force (not impulse) on shape A. Ignore stale entries beyond contact count.

    The MJWarp adapter writes point0/1 in each shape's body frame. Static Floor
    has no body, so its points are already in the world frame. Accumulate actual
    normal-force-weighted contact points, independently for each 2 ms sample.
    """
    n = len(origins)
    valid = slot < count[0]
    sa = shape_map[a.masked_fill(~valid, 0).long()]
    sb = shape_map[b.masked_fill(~valid, 0).long()]
    first = sa[:, 1] >= 0
    world, body, _ = torch.where(first[:, None], sa, sb).unbind(-1)
    other = torch.where(first, sb[:, 2], sa[:, 2])
    valid = valid & (body >= 0)
    floor = valid & (body < 4) & (other == -1)
    # Distribute inactive slots to avoid GPU atomics all contending for bin zero.
    idx = torch.where(floor, world * 4 + body, slot % (n * 4))
    fz = force[:, 2].abs().masked_fill(~floor, 0.)
    point = torch.where(first[:, None], pb, pa).masked_fill(~floor[:, None], 0.)
    total = fz.new_zeros(n * 4).index_add_(0, idx, fz).view(n, 4)
    cop = fz.new_zeros(n * 4, 3).index_add_(0, idx, point * fz[:, None]).view(n, 4, 3)
    cop = cop / total[..., None].clamp_min(1e-9) - origins[:, None]
    cop.masked_fill_(total[..., None] <= 0, torch.nan)
    peak = fz.new_zeros(n, len(BODY_NAMES), toy_count)
    if toy_count:
        hit = valid & (other >= 0)
        pair = torch.where(hit, (world * len(BODY_NAMES) + body) * toy_count + other,
                           slot % peak.numel())
        mag = force[:, :3].norm(dim=-1).masked_fill(~hit, 0.)
        peak.flatten().scatter_reduce_(0, pair, mag, reduce="amax")
    return total, peak, cop


class Bridge:
    body_names = BODY_NAMES

    def __init__(self, robot, origins, physics, toy_count):
        import newton
        import warp as wp

        self.data, self.origins, self.toy_count = robot.data, origins, toy_count
        self.root = robot.body_names.index("BASELINK")
        self.body = origins.new_tensor([robot.body_names.index(k) for k in BODY_NAMES], dtype=torch.long)
        self.joint = origins.new_tensor([robot.joint_names.index(k) for k in JOINT_NAMES], dtype=torch.long)
        if len(robot.joint_names) != 14 or len(robot.body_names) != 17:
            raise ValueError("Need the unmerged 17-link, 14-joint T1 articulation")
        self.mass = self.data.body_mass.torch.unsqueeze(-1)
        if not torch.allclose(self.mass.sum(1), origins.new_full((len(origins), 1), 16.190977), atol=1e-5):
            raise ValueError("Unexpected T1 mass or merged links")
        self.inertia = self.data.body_inertia.torch.unflatten(-1, (3, 3))
        self.offset = origins.new_tensor([[0.,0.,-.004], [0.,0.,-.004], [0.,-.025,0.], [0.,.025,0.]])
        self.radius = origins.new_tensor([.022, .022, .070, .070, .125] + [.045,.045,.035]*4)
        self.down = origins.new_zeros(4, 3)
        self.down[:, 2] = self.radius[:4]
        model, c = physics.get_model(), physics.get_contacts()
        # Map every collision shape once. -1 represents the static floor, -2 a robot shape.
        mapping = []
        foot_shapes = {}
        for path, body, world in zip(model.shape_label, model.shape_body.numpy(), model.shape_world.numpy()):
            if body >= 0:
                link = model.body_label[body].split("/")[-1]
                mapping.append((world, BODY_NAMES.index(link), -2))
                if world == 0 and link in FEET:
                    foot_shapes[link] = len(mapping) - 1
            elif "/Floor/" in path:
                mapping.append((world, -1, -1))
            elif "/Toy_" in path:
                mapping.append((world, -1, int(path.split("/Toy_")[-1].split("/")[0])))
            else:
                raise ValueError(f"Unexpected static shape: {path}")
        if sum(i >= -1 for _, _, i in mapping) != len(origins) * (1 + toy_count):
            raise ValueError("The scene must have one floor and exactly the planned toy shapes per environment")
        # Replicated shapes: resolve real cylinder axes and dimensions in the source copy.
        ids = [foot_shapes[k] for k in FEET]
        transform = wp.to_torch(model.shape_transform)[ids]
        sizes = wp.to_torch(model.shape_scale)[ids, :2]
        spec = origins.new_tensor([[.022,.0125]]*2 + [[.070,.015]]*2)
        axes = rotation(transform[:, 3:])[..., 2]
        if (not (wp.to_torch(model.shape_type)[ids] == int(newton.GeoType.CYLINDER)).all()
                or not torch.allclose(transform[:, :3], self.offset, atol=1e-6)
                or not torch.allclose(sizes, spec, atol=1e-6)
                or not (axes[:, 1].abs() > .999).all()):
            raise ValueError("T1 foot cylinder dimensions, transforms or axes disagree with the reference")
        self.cylinder_axis = axes * axes[:, 1:2].sign()
        self.offset = transform[:, :3]
        shape_map = torch.tensor(mapping, device=origins.device, dtype=torch.long)
        slot = torch.arange(c.rigid_contact_max, device=origins.device)
        self.raw = (shape_map, slot, *(wp.to_torch(x) for x in (
            c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
            c.rigid_contact_point0, c.rigid_contact_point1, c.force)))

        # Joint-force order in the Newton model may differ from the Isaac asset view.
        dofs = {(world, path.split("/")[-1]): idx for path, world, idx in
                zip(model.joint_label, model.joint_world.numpy(), model.joint_qd_start.numpy())}
        motor_ids = [[dofs[i, name + "_Joint"] for name in MOTORS] for i in range(len(origins))]
        self.motor_ids = origins.new_tensor(motor_ids, dtype=torch.long)
        self.gravity = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
        self.coriolis = wp.zeros_like(self.gravity)
        self.g, self.C = wp.to_torch(self.gravity), wp.to_torch(self.coriolis)
        self.physics = physics

    def foot_pose(self, pose):
        link = pose[:, self.body[:4]]
        R = rotation(link[..., 3:])
        offset = (R @ self.offset[..., None]).squeeze(-1)
        sole = link[..., :3] - self.origins[:, None] + offset - self.down
        axis = (R @ self.cylinder_axis[..., None]).squeeze(-1)
        return sole, axis, offset

    def contacts(self):
        fz, peak, cop = aggregate(self.origins, self.toy_count, *self.raw)
        sole, axis, _ = self.foot_pose(self.data.body_link_pose_w.torch)
        return fz, peak, sole, cop, axis

    def state(self):
        import newton

        d = self.data
        pose, vel = d.body_link_pose_w.torch, d.body_link_vel_w.torch
        R = rotation(pose[..., 3:])
        com = d.body_com_pose_w.torch[..., :3] - self.origins[:, None]
        sole, axis, offset = self.foot_pose(pose)
        fv = vel[:, self.body[:4]]
        foot_vel = fv[..., :3] + torch.linalg.cross(fv[..., 3:], offset)
        q = (d.joint_pos.torch - d.default_joint_pos.torch)[:, self.joint]
        qd = d.joint_vel.torch[:, self.joint]
        spin = qd[:, 9::4]
        axle = R[:, self.body[2:4], :, 1]
        rom = centroidal(self.mass, self.inertia, R, com, d.body_com_vel_w.torch, spin)
        root = self.root
        # Clearance uses probes. Collision failures always use solver contact forces.
        body = torch.cat((sole + self.down, com[:, self.body[4:]]), 1)
        newton.eval_inverse_dynamics_passive(
            self.physics.get_model(), self.physics.get_state_0(),
            gravity_force=self.gravity, coriolis_force=self.coriolis)
        bias = (self.g + self.C)[self.motor_ids].reshape(-1, 4, 3)
        return dict(
            base=pose[:, root, :3] - self.origins, R=R[:, root],
            v=vel[:, root, :3], omega=vel[:, root, 3:], q=q, qd=qd,
            feet=sole, foot_axis=axis, foot_vel=foot_vel, rom=rom,
            body=body, radius=self.radius.expand(len(pose), -1),
            geometry=dict(axle=axle, hub_velocity=foot_vel[:, 2:],
                          carrier_omega=fv[:, 2:, 3:] - axle * spin[..., None], bias=bias))
