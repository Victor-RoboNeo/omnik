"""Training-time imagined rollout. Live inference does not construct this."""


class IKTrajectoryWorldModelEnv:
  def __init__(self, *_args, **_kwargs):
    raise RuntimeError("IKTrajectoryWorldModelEnv is only used while training")
