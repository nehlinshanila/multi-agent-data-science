from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

class BaseAgent:
    def __init__(self, name):
        self.name = name
        self.skill_path = ROOT / "skills" / name / "SKILL.md"
        self.skill = self.skill_path.read_text(encoding="utf-8")

        parts = self.skill.split("---", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid skill file: {name}")

        self.metadata = yaml.safe_load(parts[1])
        self.instructions = parts[2].strip()

        print(f"[Agent initialized] {name}")

    def log(self, message):
        print(f"[{self.name}] {message}")
