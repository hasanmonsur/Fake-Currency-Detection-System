"""BankNoteAI scanner agent: edge capture for taka scanners.

Stdlib-only by design (see AGENT_SOLUTION_PLAN.md): the agent runs on branch
PCs, captures all seven channels from a scanner device, writes a local
capture bundle, analyses centrally over REST, receives live results over
WebSocket, and archives bundles over FTP.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
