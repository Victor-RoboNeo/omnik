"""Training-time differentiable kinematics. Live inference does not construct this."""


class DifferentiableKinematics:
  def __init__(self, *_args, **_kwargs):
    raise RuntimeError("DifferentiableKinematics is only used while training")
