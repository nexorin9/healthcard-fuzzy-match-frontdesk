# 健康卡跨院通用『主索引边角化解助手』

> 让前台/自助机在 5 秒内把『生僻字/同音字/繁简/间隔符/OCR 误差』等小错位，安静地化解为『系统里可能匹配 X 个相近档案』的提示。

![CLI Demo](./buymeacoffee.png)

## 项目背景

在医联体、跨院调阅、互联网医院、家庭医生签约等场景里，**同一名患者在不同医院/不同时期录入的主索引档案经常对不上**。

常见的小错位包括：

- **生僻字**：『䶮』(yǎn) 被读卡器或自助机 OCR 识别为『龙』，系统里既有『王䶮』也有『王龙』，人工窗口不知道是同一人。
- **同音字/近音字**：『张丽』与『张莉』、『刘洋』与『刘杨』、『李鑫』与『李新』，实际可能是同一人。
- **简繁体**：『陳曉東』与『陈晓东』、『張偉』与『张伟』——跨代际/跨地区录入差异。
- **少数民族姓名 + 间隔符**：『买买提·艾力』『买买提 艾力』『买买提艾力』(中点、全角空格、半角空格混用)。
- **OCR/读卡器误差**：『梁』↔『樑』、『户』↔『戸』、『关』↔『関』、『周』↔『周』、数字 0↔O、1↔l。
- **手输笔误**：身份证号一位手抖、姓名多打一个空格、姓名顺序错位。

这些『边角案例』占真实前台工作量不大，但**每一次都会让窗口卡 30 秒–5 分钟**，让患者投诉，让前台多打一次电话给信息科。**当前主流做法**：靠人工肉眼比对，或者干脆允许重复建档(后期病案室再合并)，后者会让医保对账、主数据治理、患者随访全部变难。

## 痛点故事线(30 秒 demo)

> 周一早 7:50，某三甲医院门诊大厅已经排了 80 多人。
> 自助机刷不出『王䶮』这位患者的档案，吐出『未建档』。
> 前台 A 老师手输『王龙』，身份证号位数对不上，提示『姓名不匹配』。
> 前台 B 老师打电话给信息科，信息科说『你先用拼音查一下吧』。拼音查到 3 个『wang long』。
> 折腾 4 分钟后找到原档案，挂号窗口已经堆了 5 张卡。

**这个项目做的事**：把上述『肉眼比对 + 电话求助 + 二次录入』三步，**在前台输入框回车那一刻**，就提示『系统里有 3 个相近档案，请人工二次确认』，并把『王䶮』『王龙』『王垅』三个候选并排展示，让前台一次性完成读卡 + 合并。

> 路线：**纯规则 + 离线匹配，不依赖 LLM 主路径**。理由：医院前台对响应时长(<1s)、可解释性(每条命中必须说出『为什么』)、审计追溯(谁合并了谁必须留痕)三方面要求极高，LLM 不可控且无法离线部署。LLM 仅在『整改清单措辞润色』等非关键环节可选。

## 模块结构

```
healthcard-fuzzy-match-frontdesk/
├── README.md                      # 本文件（中文）
├── requirements.txt               # 依赖锁定
├── .gitignore                     # 排除运行时产物
├── .env.example                   # 可配阈值（脱敏阈值、top_k、是否启用 OCR 变体等）
├── src/
│   ├── normalize/                 # 姓名归一化（简繁、中点、全角）
│   ├── pinyin/                    # 拼音转换 + 同音字表 + 多音字锁定
│   ├── match/                     # L1 身份证 / L2 拼音+生日+性别 / L3 加权模糊
│   ├── empi/                      # 主索引数据模型 + mock 生成器 + SQLite 存储
│   ├── scenario/                  # 前台场景化数据生成
│   ├── report/                    # 脱敏台账 + Markdown 整改清单
│   ├── eval/                      # 精度/召回/误合并率度量
│   ├── config.py                  # 阈值与开关集中配置
│   └── cli/                       # Click + Rich CLI 入口
│       ├── main.py                #   cli group + --version
│       ├── enroll.py              #   建档 + 匹配提示
│       ├── lookup.py              #   读卡/输入 + 匹配
│       ├── merge.py               #   人工二次确认合并 + 审计
│       ├── audit.py               #   主索引健康度审计
│       ├── demo.py                #   5–8 个边角案例演示
│       └── report.py              #   端到端报告生成
├── tests/                         # 单元 + 端到端测试
└── reports/                       # 运行时产物（被 .gitignore 排除）
```

## 目录布局

- `src/normalize/`：姓名归一化（简繁互转、中点/全角空格归一、空白折叠）。
- `src/pinyin/`：姓名→拼音 / 拼音首字母，**姓氏多音字锁定表**（尉迟、单于、长孙、解、朴、尉、仇、翟 等 200+ 姓氏）。
- `src/pinyin/homophone.py`：基于 pypinyin 词表构建反向索引，给出近音候选。
- `src/match/`：三级匹配引擎（L1 身份证 / L2 拼音+生日+性别 / L3 加权模糊）。
- `src/empi/`：主索引 Pydantic 模型 + 10 万条 mock 生成器（含生僻字/同音字/繁简/间隔符/OCR 五种变体注入）+ SQLite 内存存储。
- `src/scenario/`：前台场景化数据生成（建档/读卡/手工输入 三类，含 easy/medium/hard 三种难度）。
- `src/report/`：脱敏台账（masked PID、姓名首字母、年龄段）+ Markdown 整改清单。
- `src/eval/`：匹配质量度量（precision / recall / F1 / 误合并率，按难度分组）。
- `src/cli/`：Click + Rich CLI 子命令（enroll / lookup / merge / audit / demo / report）。

## 快速开始

```bash
# 1. 安装依赖
cd healthcard-fuzzy-match-frontdesk
pip install -r requirements.txt

# 2. 查看 CLI 帮助
python -m src.cli.main --help

# 3. 运行内置演示（5-8 个边角场景彩色面板）
python -m src.cli.main demo --pause

# 4. 生成完整端到端报告（audit + demo + ledger）
python -m src.cli.main report

# 5. 健康度审计
python -m src.cli.main audit --output reports/audit_demo.md

# 6. 单点查询
python -m src.cli.main lookup --name 尉迟恭 --id-card 110101199003078888 --birth-date 1990-03-07 --gender M

# 7. 跑全部测试
pytest -q
```

## 命令清单

| 子命令 | 用途 |
|--------|------|
| `enroll` | 前台建档，自动匹配现有主索引，绿色/黄色/蓝色提示 |
| `lookup` | 仅查询，不建档；输出 Rich 表格候选 |
| `merge` | 人工二次确认合并；写 `reports/merge_audit.jsonl` 留痕 |
| `audit` | 主索引健康度审计（变体占比、潜在重复数），输出 Markdown |
| `demo` | 内置 5–8 个边角案例演示，README 截图级 |
| `report` | 一键端到端：audit + demo + ledger + Markdown 报告 |

## 配置说明（.env.example）

```bash
# 三级匹配阈值
FMFD_L1_ID_CARD_EXACT=true
FMFD_L2_MIN_SCORE=0.85
FMFD_L3_MIN_SCORE=0.70
FMFD_L3_TOP_K=5

# 姓名相似度权重（综合分）
FMFD_NAME_LEV_WEIGHT=0.50
FMFD_NAME_JW_WEIGHT=0.30
FMFD_NAME_JACCARD_WEIGHT=0.20

# 出生日期 / 性别加分
FMFD_BIRTH_PROX_30D=0.10
FMFD_BIRTH_PROX_365D=0.05
FMFD_GENDER_MATCH=0.05

# 变体注入开关
FMFD_ENABLE_UNCOMMON=true
FMFD_ENABLE_HOMOPHONE=true
FMFD_ENABLE_TRADITIONAL=true
FMFD_ENABLE_SEPARATOR=true
FMFD_ENABLE_OCR=true

# 注入比例（基础 10 万条）
FMFD_RATIO_UNCOMMON=0.10
FMFD_RATIO_HOMOPHONE=0.08
FMFD_RATIO_TRADITIONAL=0.05
FMFD_RATIO_SEPARATOR=0.12
FMFD_RATIO_OCR=0.07
```

## 合规说明

- 本工具**不存储、不上传任何真实患者数据**。所有 demo 数据均为本地合成 mock（含 800+ 真实姓名 + 200+ 真实姓氏，但身份证号、手机号、生日均为合成）。
- 主索引 SQLite 默认为**内存数据库**(`sqlite3.connect(':memory:')`)，进程退出即销毁；如确需落盘，使用 `--db-path reports/empi.db`，但请勿提交到仓库。
- 脱敏台账只保留：masked PID（前 6 后 4 中间 **** 的身份证号）、姓名拼音首字母、年龄段、性别、来源系统、创建年份。**不出现完整姓名/完整身份证号/完整手机号**。
- 人工合并必须通过 `merge` 子命令交互式二次确认，并写入 `reports/merge_audit.jsonl` 审计行（含 operator / reason / 时间戳）。
- 本项目**不替代**院内正式的主索引合并流程，仅作为**前台辅助提示与人工合并留痕工具**。

## 技术栈

- Python 3.10+
- `pypinyin`（多音字处理）+ 内置姓氏锁定表
- `opencc-python-reimplemented`（简繁互转）
- `python-Levenshtein`（编辑距离）+ `jellyfish`（Jaro-Winkler）
- `click`（CLI）+ `rich`（彩色终端 + 表格 + 进度条）
- `pydantic`（数据模型）+ `python-dotenv`（配置）
- `pytest`（测试）

**为什么不用 LLM 主路径？** 前台响应时长 < 1s、可解释性（每条命中必须说出『为什么』）、审计可追溯三方面硬性要求，与 LLM 不可控 + 离线部署难的特性冲突。LLM 仅在『整改清单措辞润色』等非关键环节可选。

## Credits

- 主索引匹配参考行业实践：MPI（Master Patient Index） / EMPI（Enterprise MPI） 算法框架。
- 简繁转换：OpenCC（Open Chinese Convert）词表。
- 拼音与多音字：pypinyin 内置 `pinyin_dict.txt` 词表。
- 国内医院场景隐喻参考：医联体主索引治理、医保结算身份对齐、家医签约档案去重。

## License

MIT

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |