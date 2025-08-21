from typing import Dict, Any
from flip_psro.helmets.Helmet import Helmet


class ConfigHelmet(Helmet):
    """Helmet that processes configuration artifacts.

    This helmet loads and processes the configuration files (base_config.yaml,
    defender_config.yaml, attacker_config.yaml) from a run.
    """

    def process(self) -> Dict[str, Dict[str, Any]]:
        """Process configuration artifacts.

        Returns:
            Dictionary containing the processed configurations:
            {
                "base": {...},
                "defender": {...},
                "attacker": {...}
            }
        """
        if not self.run_id:
            raise ValueError("ConfigHelmet requires a specific run_id")

        configs = {}
        for config_type in ["base", "defender", "attacker"]:
            artifact_path = f"{config_type}_config.yaml"
            configs[config_type] = self._load_yaml(self.run_id, artifact_path)

        return configs