"""ai-data-analyst: an autonomous data analyst agent.

Ask a question in plain English; the agent plans the analysis, runs it
against CSV/SQLite data, verifies the numbers by an independent path,
charts the results, and writes a cited Markdown report.
"""

from .agent import DataAnalystAgent
from .config import Settings
from .models import AnalysisPlan, Finding, Report

__all__ = ["DataAnalystAgent", "Settings", "AnalysisPlan", "Finding", "Report"]
__version__ = "0.1.0"
