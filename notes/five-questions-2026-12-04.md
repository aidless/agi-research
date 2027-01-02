# 五问 full 级审计 — agi-research（2026-12-04）

测量环境：Linux，Python 3.12；仓库 111 个 `.py` / 24,508 行，349 个 `.md` / 66,468 行。
边界：本机无 GPU、无 DeepSeek API 凭据（`models.yaml` 只有接口定义），**所有 RL 实验（H10/Y 线/A–F 项目）未复跑 → 一律标「未测量」**。能跑的只有纯 CPU 件：LTL 验证器、4 个 hygiene 测试、数据审计脚本、图脚本。
`python3 scripts/resource-guard.py --check` → rc=0（测前已过闸）。

---

## 1. 性能 ×100 —— 采纳（方案已验证，未落地）

**先测量**（命令：`cd '/home/liuzewen/F:\deepseek' && python3 /tmp/fq/bench_ltl_arrays.py`，原样输出）：

```
equivalence: 5 rules x 5 traces identical (graded freq + verify) = True
n=  100: base=    15.93ms arrays=  0.09ms speedup=   183.6x
n=  200: base=    57.43ms arrays=  0.10ms speedup=   600.2x
n=  400: base=   206.49ms arrays=  0.30ms speedup=   694.2x
n=  800: base=   781.89ms arrays=  0.37ms speedup=  2106.8x
n= 1600: base=  2746.45ms arrays=  0.45ms speedup=  6138.6x
```

**瓶颈（path:line）**：`projects/project_e_verification/code/ltl_verifier.py:142` 的
`n_sat = sum(1 for t in range(len(trace)) if evaluate_ltl(rule, trace, t))` 对每个 t 从头调 `evaluate_ltl`，而后者每次都把**字符串**重新拆：
- `ltl_verifier.py:81/84/87` 用 `startswith`/`in` 逐层拆括号与算子；
- `ltl_verifier.py:126` → `evaluate_atom` → `:52 parse_ltl_atom` **每次求值都跑一遍正则**；
- `ltl_verifier.py:113/119` 的 `EVENTUALLY`/`ALWAYS` 在每个 t 再扫一遍后缀。

合起来最坏 O(|φ|·n²)。实测基线也复现了二次增长：`n=100 16.26ms / n=200 40.91ms / n=400 207.04ms`（`/tmp/fq/bench_ltl.py`）。

**改法**：公式只解析一次成 AST，再**自底向上算满足度数组**（`ALWAYS`/`EVENTUALLY`/`UNTIL` 各逆序扫一次）→ O(|φ|·n)。
等价性已证：5 条规则 × 5 条轨迹，`graded_truth` 频率与 `verify_rule` 逐位相同（脚本内 `assert` 通过，见上面输出第一行）。

**收益**：n=400 694×，n=1600 6,139× —— 100× 目标达标，且倍数随 n 增长（复杂度差异，不是常数优化）。
**未落地的原因**：本仓库没有 LTL 单测（见第 5 节 c），改动仓库内已投稿代码需先有测试；方案与脚本在 `/tmp/fq/bench_ltl_arrays.py`、`/tmp/fq/ltl_ast.py`，见待办。

---

## 2. 删掉一半代码保留功能 —— 不采纳

**先测量**（`python3 - <<'PY' … sha256 全量比对 …` 原样输出）：

```
py files: 111 lines: 24508 dup groups: 0
md files: 349 lines: 66468
```

- 内容完全重复的 `.py`：**0 组**（111 文件 sha256 全量分组）。
- 一次性脚本：**16 文件 / 1,725 行 = 7.0%**（`experiments_log/_fix_pz_dmc{,2,3}.py`、`_md_to_{html,pdf,pdf2,pdf3,pdf4}.py`、`_patch_h1{,_2}.py`、`_patch_v03.py`、`papers/_arxiv_sha256.py`、`_fill_{cover_letter_v0_6_1,section_7_7,y5}.py`、`_finalize.py`）。全删也只回收 7.0%。
- 要删到 50%（12,254 行），只能砍实验变体或其论文数字的来源：`pz_maddpg_v2/v3/v4/v6/v7/v8` + `pz_maddpg_trusthead_same_agent.py` 共 3,150 行，而 `papers/*.md` 引用它们（`pz_maddpg_v3` 6 次、`v6` 5 次、`v8` 7 次，`grep -rho` 统计）——删掉即破坏论文数字可复算性，属于题面禁的「缩功能凑数」。

结论：冗余不在代码而在**文档**（`thesis_draft` v0.1/v1.0/v1.1/v2.0 四个 md 共存 + v3.0 仅 PDF），但第 2 条限「代码」，故不采纳。

---

## 3. 找出所有边界与逻辑漏洞 —— 采纳（2 个真语义 bug + 2 个工程缺口）

### H1 括号剥离不看配对 → 静默错答（真漏洞）
`ltl_verifier.py:81`：`if formula.startswith("(") and formula.endswith(")"): return evaluate_ltl(formula[1:-1], …)` —— 只看首尾字符，不看括号是否配对。
复现（`landed=True, in_pad=False`，`python3 -` 原样输出）：

```
  '(landed()) AND (in_pad())' -> True (correct: False)
  'landed() AND in_pad()'     -> False (correct: False)
  '(landed()) OR (in_pad())'  -> True (correct: True)
```

机制：strip 后得 `landed()) AND (in_pad(`，顶层 ` AND ` 处的 depth 已是 −1（`:87-100` 的循环不命中）→ 落到 `:126 evaluate_atom`，被 `:52` 正则 `(\w+)\(([^)]*)\)` 截成 `landed()`，**后半段直接丢弃**。带括号的 `AND` 公式会静默给出错答案，不抛异常——这是最危险的一类。

### H2 `NOT` 优先级错（真漏洞）
`ltl_verifier.py:84`：`NOT ` 直接吃掉**剩余整串**，即 `NOT A AND B` 被算成 `NOT (A AND B)`。
复现（`landed=True, in_pad=False`）：

```
  'NOT landed() AND in_pad()' -> True (correct (NOT True) AND False = False)
  'NOT (landed() AND in_pad())' -> True (correct True)
```

### H3 「数据审计门」不可能失败（工程缺口，最严重）
`experiments_log/_data_audit.py`：
- 全文**无** `assert` / `sys.exit` / `raise`（`grep -n "assert\|sys.exit\|raise" experiments_log/_data_audit.py` → 0 命中）；
- `:75-82` 唯一的检查是 `if needle in text:`（子串出现），`:84-93` 只打印 `NOT FOUND`；
- `:11-14` 加载的 4 个 JSON（`n20/n20b/n100/v8_sanity`）**全文再无引用**（`grep -n` 仅命中这 4 行定义）；
- `:20-72` 的 `targets` 32 条全是手抄字面量，值一律 `None`；
- `Makefile:108-109`：`test: audit` + `@echo "All tests pass."` —— **永远打印 "All tests pass."**。

实测 `python3 experiments_log/_data_audit.py` rc=0。结论：这个"交叉核对每个数字"的门，既不读数据也不比较，任何数字写错都拦不住。它不是门，是打印机。

### H4 37 个文件硬编码 `E:\agi-research`（可复现性缺口）
分布：`projects/` 22、`experiments_log/` 9、`bin/` 4、`papers/` 1、根 1。
实测（`cd /tmp/fq/figrun && python3 <repo>/papers/make_figures.py`）：

```
FileNotFoundError: [Errno 2] No such file or directory: 'E:\\agi-research/papers'
```

`papers/make_figures.py:25-27`：`LOGS = Path(r"E:\agi-research")` / `PAPERS = LOGS / "papers"` / `PAPERS.mkdir(exist_ok=True)`（还缺 `parents=True`）。同类硬编码在 `projects/project_e_verification/code/dlr_attention.py:30`、`dlr_lunarlander.py:23`、`dlr_train_full.py:34`、`govbench_dlr_adapter.py:46` —— 这 22 个「验证项目」代码在 Linux/CI 上连 import 都过不去。

**不修的边界（写明理由）**：H1/H2 需要重写公式解析（不能只打补丁），本仓库已投稿，改动必须先有单测（见待办）；H3/H4 属工程面，按「审计为主」只报不改。

---

## 4. 假设无限时间重审方案 —— 采纳（方向：先建单一数据源）

**现状证据**：论文数字的唯一"校验"是手抄 needle（H3）；数据 JSON 加载后不用；同一数字被要求出现在 4–10 个 md 里（audit 的设计前提本身就在鼓励复制粘贴）。

**今天重做**：实验结果只落 JSON（`experiment_id, seed, metric, value, cmd, git_sha`），论文用占位符按 key 引用，CI 用重算+断言替代子串检查，图从同一 JSON 生成。判据：删掉一个数字，CI 必须红。

**当前最贵的一个决定**：把结果当成"要粘进散文的文字"而不是"可直接引用的数据"。代价 = 每次改数字要人工过 4–10 个文件 + 错误只能靠人眼（H3 的根因就在这里）。这不是工具选择，是数据模型选择。

**只是更优雅、不必要**：再把仓库拆成 6 个独立包（迁移成本高，收益是组织性）。

**与第 1/2 条交叉**：第 1 条的 O(n²) 与第 2 条的不可删，都源自"代码/数据/文稿混在一个 24.5k 行目录里、按时间堆版本"——单一数据源不改，优化与瘦身都只能局部做。

---

## 5. 顶级工程师打磨 —— 采纳 3 条（每条带判据）

| # | 现状证据 | 改法 | 验证方式 |
|---|---|---|---|
| a | `_data_audit.py` 无 assert/exit，`make test` 恒打印 "All tests pass."（rc 恒 0） | 每个 needle 必须有期望文档集合，缺失即 `sys.exit(1)`；加 `--selftest`（删一个数字的副本必须红） | 注入违规后 rc≠0 |
| b | 37 处 `E:\` 硬编码；`make figures` 在 Linux 直接抛 FileNotFoundError | 统一 `AGI_ROOT = Path(os.environ.get("AGI_ROOT", Path(__file__).parents[1]))` | `grep -rc 'E:\\\\' --include=*.py .` → 0 且 `make figures` 在 Linux 通过 |
| c | `python3 -m pytest -q tests` → `4 passed in 0.30s`，4 例全是 hygiene，**覆盖不到** `ltl_verifier.py:74-126` | 加 3 例：括号嵌套 `(a) AND (b)`、`NOT` 优先级、`UNTIL` 迟到边界 | H1/H2 的复现式即前两例（现在必红） |

---

## 待办 / 未做

1. **未测量**：H10/Y 线/A–F 全部 RL 实验与论文数字一致性（需 GPU + DeepSeek API），本机无凭据 → 未复跑。这正是 H3 的后果：没有可执行的数字门，任何人都无法自证。
2. 第 1 条优化**未落地**：需先在 `tests/` 加 LTL 单测（第 5 节 c），再把 `/tmp/fq/ltl_ast.py` 的 AST+数组实现并入 `ltl_verifier.py`（对外签名 `verify_rule`/`graded_truth` 不变）。
3. H1/H2 只给复现未改代码（已投稿仓库，改动需评审）。
4. H4 的 37 处路径未修。
5. 图脚本 `experiments_log/_mk_{figures,more_figures,global_fig}.py`（`Makefile:61-64`）未逐个跑（会写仓库内 `papers/figures_v2/`），只核了其中不含 `E:\` 字样 → **未测量**。
