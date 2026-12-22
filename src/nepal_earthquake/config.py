"""Configuration objects for the Nepal earthquake pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    """Expected input files for the authorised Nepal survey data."""

    root: Path

    @property
    def structure(self) -> Path:
        return self.root / "building_structure.csv"

    @property
    def damage(self) -> Path:
        return self.root / "building_damage.csv"

    @property
    def demographics(self) -> Path:
        return self.root / "household_demographics.csv"

    @property
    def id_map(self) -> Path:
        return self.root / "id_map.csv"

    def required(self, include_demographics: bool = False) -> list[Path]:
        files = [self.structure, self.damage, self.id_map]
        if include_demographics:
            files.append(self.demographics)
        return files

    def validate(self, include_demographics: bool = False) -> None:
        missing = [str(path) for path in self.required(include_demographics) if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing authorised input file(s): " + ", ".join(missing))
