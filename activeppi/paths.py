"""Checkout paths shared by the command-line tools and simulator adapters."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKCELL = ROOT.parent / "sim_check/delivery/simulation-environments/environments/ur5e_workcell"
KITCHEN_SCENE = ROOT.parent / "eai_background/outputs/mobile_aloha_kitchen_assets/scene.usda"
