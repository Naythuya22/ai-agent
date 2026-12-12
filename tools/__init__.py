"""Tools package for agent mode."""
from __future__ import annotations

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from tools.file import ALL_TOOLS as FILE_TOOLS
from tools.shell import run_command
from tools.python_runner import run_python
from tools.android_intent import ALL_TOOLS as ANDROID_TOOLS
from tools.web_search import ALL_TOOLS as WEB_TOOLS
from tools.smart_search import smart_search
from tools.memory import (
    memory_read, memory_write, memory_search, memory_forget,
)
from tools.audit import self_audit, capability_list
from tools.skills_agent import (
    ALL_TOOLS as SKILL_TOOLS,
    propose_skill,
    skill_outcome,
    use_skill,
)
from tools.memory_agent import (
    ALL_TOOLS as MEMORY_TOOLS,
    list_memory,
    propose_memory,
)
from tools.agents import ALL_TOOLS as AGENT_TOOLS
from tools.delegate_code import ALL_TOOLS as DELEGATE_CODE_TOOLS
from tools.routines import ALL_TOOLS as ROUTINE_TOOLS
from tools.finance import ALL_TOOLS as FINANCE_TOOLS
from tools.finance_add import ALL_TOOLS as FINANCE_ADD_TOOLS
from tools.screen import ALL_TOOLS as SCREEN_TOOLS
from tools.stt_dict_tools import ALL_TOOLS as STT_DICT_TOOLS
from tools.noticing_tools import ALL_TOOLS as NOTICING_TOOLS
from tools.habit_tools import ALL_TOOLS as HABIT_TOOLS
from tools.team_brief_tools import ALL_TOOLS as TEAM_BRIEF_TOOLS

ALL_TOOLS = (
    list(FILE_TOOLS)
    + [run_command, run_python]
    + list(ANDROID_TOOLS)
    + list(WEB_TOOLS)
    + [smart_search]
    + [memory_read, memory_write, memory_search, memory_forget]
    + [self_audit, capability_list]
    + list(SKILL_TOOLS)
    + list(MEMORY_TOOLS)
    + list(AGENT_TOOLS)
    + list(DELEGATE_CODE_TOOLS)
    + list(ROUTINE_TOOLS)
    + list(FINANCE_TOOLS)
    + list(FINANCE_ADD_TOOLS)
    + list(SCREEN_TOOLS)
    + list(STT_DICT_TOOLS)
    + list(NOTICING_TOOLS)
    + list(HABIT_TOOLS)
    + list(TEAM_BRIEF_TOOLS)
)

__all__ = [
    "ALL_TOOLS", "run_command", "run_python", "ANDROID_TOOLS", "WEB_TOOLS",
    "smart_search",
    "memory_read", "memory_write", "memory_search", "memory_forget",
    "self_audit", "capability_list",
    "propose_skill", "use_skill", "skill_outcome",
    "DELEGATE_CODE_TOOLS",
]
