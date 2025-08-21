from poolflip.agents.PeriodicAggressiveCheck import PeriodicAggressiveCheckAgent


class UnbeatablePeriodicAggressiveCheckAgent(PeriodicAggressiveCheckAgent):
    """
    A version of PeriodicAggressiveCheckAgent that acts on every turn (phase=1).

    Behavior:
    - Always performs a CHECK.
    - On the step after a CHECK, if it doesn't control the resource, it FLIPs.
    - Never sleeps.
    """

    def __init__(self, delay: int | None = None):
        super().__init__(phase=1, delay=delay)

    def __repr__(self):
        return f"UnbeatablePeriodicAggressiveCheckAgent(delay={self.delay})"
