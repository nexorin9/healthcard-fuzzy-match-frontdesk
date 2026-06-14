"""测试公共配置.

负责把项目根目录加入 sys.path,使 ``import src.xxx`` 在任何工作目录下
都能被 pytest 解析。

pyproject.toml / setup.cfg 也可以做同样的事,但本项目刻意保持轻依赖,
因此显式 conftest 更直观。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 项目根目录(healthcard-fuzzy-match-frontdesk/)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 加入 sys.path 头部,优先于 site-packages,避免命名冲突
_PROJECT_ROOT_STR = str(_PROJECT_ROOT)
if _PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT_STR)

# 让 pytest 输出文件位置时使用相对路径(更短)
os.environ.setdefault("PYTHONPATH", _PROJECT_ROOT_STR)


def pytest_configure(config):  # noqa: D401  # pytest hook
    """在 pytest 启动时打印 import root,方便调试."""
    # 不做任何强制动作,只是声明 hook 存在,避免 pytest 报"未注册的 hook"
    return None