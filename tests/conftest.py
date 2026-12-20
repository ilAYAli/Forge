"""Tests run the same inside and outside tmux.

Inside an agent's tmux pane, notify_target() asks tmux for the pane (one more
subprocess.run), which used up the results tests mock for their own calls.
"""
import os

for name in ("TMUX_PANE", "FORGE_NOTIFY_TARGET"):
    os.environ.pop(name, None)
