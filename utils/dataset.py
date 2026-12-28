# Adopted from https://github.com/guandeh17/Self-Forcing & https://github.com/YoungRaeKimm/MemRoPE
# Supports both single-prompt (.txt) and multi-segment interactive (.jsonl) benchmarks.

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Single-prompt dataset reading one prompt per line from a `.txt` file."""

    def __init__(self, prompt_path: str, extended_prompt_path: Optional[str] = None):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.strip() for line in f if line.strip()]

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.strip() for line in f if line.strip()]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self) -> int:
        return len(self.prompt_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        batch: Dict[str, Any] = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


class InteractivePromptDataset(Dataset):
    """Multi-segment interactive dataset reading JSONL stories (prompts + optional shot_plans)."""

    def __init__(self, jsonl_path: str, shot_plans_path: Optional[str] = None):
        self.rows: List[Dict[str, Any]] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

        self.shot_plans_by_idx: Dict[str, Any] = {}
        if shot_plans_path:
            with open(shot_plans_path, encoding="utf-8") as sf:
                self.shot_plans_by_idx = json.load(sf)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        prompts = row.get("prompts") or row.get("prompts_list")
        if not prompts:
            raise ValueError(f"Row {idx} in interactive JSONL has neither 'prompts' nor 'prompts_list'.")
        return {
            "idx": idx,
            "prompts": list(prompts),
            "shot_plans": self.shot_plans_by_idx.get(str(idx)) or row.get("shot_plans"),
        }
