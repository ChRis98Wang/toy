"""Named Isaac Lab training presets for T1. No simulator or robot import needed."""

from t1.gait import SmoothCat, Trot

CAT = "cat-progressive"
TROT = "trot-risk"
TASKS = (CAT, TROT)


def configure(args):
    """Apply the selected preset and keep the original CLI for unnamed runs."""
    if args.lab_task:
        if args.backend not in (None, "isaaclab"):
            raise ValueError("--lab-task requires the Isaac Lab backend")
        args.backend = "isaaclab"
        cat = args.lab_task == CAT
        risk = "off" if cat else "expected"
        if args.toy_risk not in (None, risk):
            raise ValueError(f"{args.lab_task} requires --toy-risk {risk}")
        if cat:
            if args.contact_course not in (None, "progressive"):
                raise ValueError("cat-progressive requires a progressive course")
            args.continue_on_contact = True
            args.contact_course = "progressive"
        elif args.continue_on_contact or args.contact_course:
            raise ValueError("trot-risk requires strict contact termination")
        args.toy_risk = risk
    args.backend = args.backend or "mjlab"
    args.toy_risk = args.toy_risk or "off"
    args.dr_profile = args.dr_profile or ("deploy" if args.lab_task else "off")
    args.waypoint_mode = args.waypoint_mode or ("fan" if args.lab_task else "straight")
    args.gait = SmoothCat.name if args.lab_task == CAT else Trot.name


def gait_settings(gait):
    if gait == SmoothCat.name:
        return dict(gait=gait, frequency=SmoothCat.frequency, duty=SmoothCat.stance_fraction,
                    speed=SmoothCat.nominal_speed, lift=SmoothCat.step_height, precision=True)
    if gait == Trot.name:
        return dict(gait=gait, frequency=1.65, duty=.60, speed=.20, lift=.079, precision=True)
    raise ValueError(f"Unknown Lab gait {gait}")
