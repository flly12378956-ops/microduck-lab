"""R2 offline workbench. No camera, sensor, network or physical serial connection."""

import argparse
import csv
import datetime as dt
import html
import json
import os
import platform
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "private"
TASKS = {
    "prep": "准备私人空表",
    "demo": "合成倾斜、回放与历史统计",
    "bus": "两种协议虚拟串口",
    "axis": "单轴与双点方向演练",
    "safe": "停止、任务与时序故障",
    "interlock": "合成十五轴整轮检查",
    "sensors": "虚拟采集与拒收演练",
    "walk": "四组步态对照",
    "stress": "摩擦、延迟、噪声及收步窗口",
    "matrix": "43 个质量与重心假设",
    "candidate": "三种参考地面的步态和收步比较",
    "holdout": "固定方案的六十组留出条件",
    "inertia": "固定方案的质量、偏心和高度假设",
    "brake": "定时收步窗口与旧方案比较",
    "late": "第二收步窗口的时间重放",
    "match": "从平地角速度历史判断提前收步",
    "veto": "两道监控保守试验",
    "desk": "生成当前副本的进度盘点",
    "dossier": "15 轴档案交叉复核",
    "intent": "中文指令和丢失锁定回放",
    "target": "合成相机与 A4 七号纸靶",
    "vision": "无相机巡检与标记卡",
    "gpu": "本地照片变化试验",
    "fit": "R2 的虚拟量规与线束间距",
    "verify": "离线软件回归",
    "axes": "仅查轴表",
    "d3": "仅查 D3 表",
    "mass": "单秤记录",
    "com": "四点平台记录",
    "load": "已记录整机质量的条件仿真",
    "two": "双点记录",
    "steps": "录像四步复核",
    "review": "两轮静置数据复核",
    "noise": "静置残差条件仿真",
    "trial": "合成质量与静置残差对照",
    "combine": "整机质量与两次静置联合复算",
}
LOCAL = {
    "fit",
    "axes",
    "d3",
    "mass",
    "com",
    "load",
    "two",
    "steps",
    "review",
    "noise",
    "combine",
    "gpu",
}


def file_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    if path.exists() or path.is_symlink():
        print("保留原件", path.name)
        return
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)


def prep(base):
    from tools import inspect_d3, step_log, weigh_in, two_point

    base.mkdir(parents=True, exist_ok=True)
    with (ROOT / "bench" / "records" / "axes.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        axes = list(csv.reader(f))
    for name, rows in (
        ("axes", axes),
        ("d3", inspect_d3.template()),
        ("mass01", weigh_in.template("single")),
        ("com01", weigh_in.template("four")),
        (
            "parts",
            [
                ["项目", "已含在当前机体", "另称_g", "当前装配或缺失说明", "照片编号"],
                *[
                    [x, "", "", "", ""]
                    for x in [
                        "机体现状",
                        "未接电池",
                        "固定带和护套",
                        "后罩和紧固件",
                        "微雪和U2D2",
                        "两路稳压",
                        "Jetson和散热",
                        "IMU和走线",
                        "足垫",
                        "急停机载部分",
                        "相机及支架_可选",
                        "测距_可选",
                        "其他",
                    ]
                ],
            ],
        ),
        (
            "terminal",
            [
                [
                    "端点",
                    "断电极性和线标签",
                    "核准工作范围及来源",
                    "无载_V",
                    "假负载最低_V",
                    "最高_V",
                    "电流峰值_A",
                    "温升_K",
                    "硬切后残压与时间",
                    "防再启验证",
                    "复核人与仪器",
                    "处置",
                ],
                *[
                    [x] + [""] * 11
                    for x in [
                        "朗宇输出",
                        "好盈输出",
                        *(r[0] for r in axes[1:]),
                        "Jetson独立",
                    ]
                ],
            ],
        ),
        (
            "shift",
            [
                [
                    "日期与批号",
                    "周次或阶段",
                    "实际配置和电源状态",
                    "唯一变量",
                    "开始前条件",
                    "文件名",
                    "预期",
                    "实见",
                    "异常与停止",
                    "退回阶段",
                    "下次动作",
                    "复核",
                ],
            ],
        ),
        (
            "gates",
            [
                [
                    "编号",
                    "必要证据",
                    "当前结果",
                    "证据文件或照片",
                    "复核或未通过原因",
                    "复查日期",
                ],
                *[
                    [k, v, "未复核", "", "", ""]
                    for k, v in (
                        ("A", "断电机械、螺钉啮合、夹线与绝缘"),
                        ("B", "D3 裸线与全束回流、线径端子、保护额定"),
                        ("C", "J16 单独启动、空板枚举、传感器电平"),
                        ("D", "质量与载荷、IMU 两轮、时序基线"),
                        ("E", "防跌承重、双路直流硬切、无自动复电、假负载"),
                        ("F", "独立卸载单机身份、扭矩关闭、配置与回读"),
                        ("G", "双点、方向、限位、回差、逐轴证据"),
                        ("H", "受审驱动、独立看门狗、故障注入、人员"),
                        ("I", "空载单轴、整机悬空、支撑与硬切实测"),
                        ("J", "双足与转移、分级接触、实地停止包络"),
                        ("K", "四步、重复、热和电源记录"),
                        ("L", "静态感知、距离与障碍覆盖、受控演示"),
                    )
                ],
            ],
        ),
    ):
        write_rows(base / (name + ".csv"), rows)
    feet = base / "feet01.csv"
    if not (feet.exists() or feet.is_symlink()):
        step_log.template(feet)
    two = base / "two.csv"
    if not (two.exists() or two.is_symlink()):
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(two_point.__file__)),
                "template",
                "--out",
                str(two),
            ],
            cwd=ROOT,
            check=True,
            timeout=20,
        )
    print("PREP |", base, "| 10 张本地表。已有文件保留，缺项留空。")


class Hold(Exception):
    def __init__(self, reason, code=2):
        self.code = code
        super().__init__(reason)


class Run:
    def __init__(self, task, folder):
        self.task = task
        self.dest = folder
        folder.mkdir(parents=True, exist_ok=False)
        self.logs = []
        self.notes = []
        self.authorizes_motion = False
        self.started = time.monotonic()
        print(
            "记录",
            folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder.name,
            flush=True,
        )

    def call(self, *args, allowed=(0,), limit=240):
        cmd = [str(a) for a in args]
        n = len(self.logs) + 1
        label = shlex.join(["python3", "-B", *cmd]).replace(str(ROOT) + os.sep, "")
        print(f"· {n:02}", label, flush=True)
        record = dict(
            command=label, log=f"log{n:02}.txt", expected=list(allowed), result=None
        )
        self.logs.append(record)
        before = time.monotonic()
        with (self.dest / record["log"]).open("x", encoding="utf-8") as f:
            res = subprocess.run(
                [sys.executable, "-B", *cmd],
                stdin=subprocess.DEVNULL,
                cwd=ROOT,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=limit,
                env=dict(
                    os.environ,
                    PYTHONUTF8="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                ),
            )
        record.update(
            result=res.returncode, seconds=round(time.monotonic() - before, 2)
        )
        content = (self.dest / record["log"]).read_text(
            encoding="utf-8", errors="replace"
        )
        print(content.strip()[-(1550 if res.returncode else 520) :], flush=True)
        if res.returncode not in allowed:
            why = "有待复核项目" if res.returncode == 1 else "本步未通过"
            raise Hold(
                f"{why}，见 {record['log']}。请保留本次记录。",
                1 if res.returncode == 1 else 2,
            )
        return res.returncode, content

    def note(self, s):
        self.notes.append(s)
        print("•", s, flush=True)

    def finish(self, text, code):
        summary = dict(
            task=self.task,
            title=TASKS[self.task],
            status=text,
            rc=code,
            authorizes_motion=False,
            logs=self.logs,
            notes=self.notes,
            python=platform.python_version(),
            system=platform.system(),
            duration_s=round(time.monotonic() - self.started, 2),
        )
        (self.dest / "run.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
        )
        esc = html.escape
        links = []
        for path in sorted(self.dest.rglob("*")):
            name = path.relative_to(self.dest).as_posix()
            if (
                not path.is_file()
                or name.startswith("log")
                or path.suffix.lower()
                not in (".json", ".html", ".csv", ".svg", ".pdf", ".png", ".md")
            ):
                continue
            if (
                any(t in name for t in ("_state.csv", "_before1.png", "_before2.png"))
                or name.count("/") > 3
            ):
                continue
            links.append(f'<a href="{esc(name)}">{esc(name)}</a>')
        rows = []
        for log in self.logs:
            value = esc(
                (self.dest / log["log"]).read_text(encoding="utf8", errors="replace")[
                    -2400:
                ]
            )
            rows.append(
                f"<details><summary>{log['log']} · 返回 {log['result']} · {esc(log['command'])}</summary>"
                f'<pre>{value}</pre><a href="{log["log"]}">完整记录</a></details>'
            )
        (self.dest / "index.html").write_text(
            f"""<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(TASKS[self.task])}</title>
<style>body{{max-width:940px;margin:auto;padding:30px 6vw;font:16px/1.7 system-ui,sans-serif;color:#152c42;background:#f8faf9;overflow-wrap:anywhere}}h1{{font-size:26px;margin:4px 0}}small,a{{color:#006559}}a{{display:inline-block;padding:5px 10px 5px 0}}b{{color:{"#9d3004" if code else "#146258"}}}section,details{{background:white;border:1px solid #dce4e6;padding:14px;margin:12px 0;border-radius:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;padding:9px;background:#edf5f6}}summary{{cursor:pointer}}p{{margin:6px 0}}</style>
<small>MICRODUCK / R2 · {esc(self.dest.name)}</small><h1>{esc(TASKS[self.task])}</h1><b>{esc(text)}</b>
<p>离线处理，无实物动作权限。检查已完成的项目与失败项。子命令返回 0 仅代表程序完成。</p>
<section>{"".join("<p>" + esc(s) + "</p>" for s in self.notes) or "查看原始输出，按手册复核。"}</section>
<h2>结果文件</h2><section>{" ".join(links)}</section><h2>逐条运行记录</h2>{"".join(rows)}
<p>本机记录含环境信息。不要上传到公开仓库。</p></html>""",
            encoding="utf8",
        )
        print(
            text,
            "|",
            (
                self.dest.relative_to(ROOT)
                if self.dest.is_relative_to(ROOT)
                else self.dest
            )
            / "index.html",
            flush=True,
        )


def describe_load(run, folder):
    report = file_json(folder / "inertia.json")
    run.note(f"假设试验 {report['run_count']} 项。旧模型固定上身，质量差全部计到躯干。")
    rows = [r for x in report["studies"] for r in x["rows"]]
    if len(report["studies"]) == 1:
        for r in rows:
            run.note(
                f"{r['mode']} · {r['terrain']} | 落脚 {len(r['landings'])} 次，饱和 {r['saturation_substeps']} 子步，筛查 {r['checks_pass']}。"
            )
        return
    for mode in ("nominal", "trim", "matched_trim"):
        for terrain in ("level", "pulse", "strip"):
            group = [r for r in rows if r["terrain"] == terrain and r["mode"] == mode]
            run.note(
                f"{mode} · {terrain} | 满足全部模型筛查 {sum(r['checks_pass'] for r in group)}/{len(group)}。"
            )


def evaluate(a, r):
    task = a.task
    d = r.dest
    call = r.call
    if task == "demo":
        call("-m", "microduck_lab", "demo", "--scenario", "tilt", "--out", d / "tilt")
        call("-m", "microduck_lab", "replay", d / "tilt")
        call("-m", "microduck_lab", "waves")
        call("tools/inspect_d3.py", "--demo")
        call("tools/weigh_in.py", "--demo")
        call("tools/step_log.py", "--demo")
        r.note(
            "打开 tilt/report.html 查看首次停止。D3 和四步反例故意包含错误。此处没有读取任何真实记录。"
        )
    elif task in ("trial", "combine"):
        demo = task == "trial"
        opts = ("--demo",) if demo else ("--root", PRIVATE, "--axes=" + a.axes)
        folder = d / "joint"
        call(
            "tools/field_trial.py",
            *opts,
            "--out",
            folder,
            "--workers",
            min(8, a.workers),
            limit=900,
        )
        rep = file_json(folder / "report.json")
        if (
            rep["demo"] is not demo
            or rep["hardware_output"] is not False
            or rep["hardware_validated"] is not False
            or rep["motion_permitted"] is not False
            or len(rep["rows"]) != 18
        ):
            raise Hold("联合复算的来源或结果标记异常。")
        call(
            "tools/field_view.py",
            "--report",
            folder / "report.json",
            "--out",
            folder / "compare.html",
        )
        r.note(
            ("合成输入" if demo else "手填质量和两轮记录，来源须人工核对")
            + "。打开 joint/compare.html 与 joint/readout.md。原 F00 模型只给上身增减质量。"
        )
        for i in range(0, 18, 3):
            rows = rep["rows"][i : i + 3]
            it = rows[0]
            r.note(
                f"{it['mass_g']:.3f} g · {it['terrain']} | 无残差、A、B 三次落脚数 "
                + "/".join(str(len(x["landings"])) for x in rows)
                + f"。七项合格 {sum(x['checks_pass'] for x in rows)}/3，最大饱和子步数 {max(x['saturation_substeps'] for x in rows)}。"
            )
        r.note("两个静置片段不能代表走路时的振动，仿真成功也不授权实机动作。")
    elif task == "fit":
        call("tools/check_head_routes.py", d / "cables")
        paths = file_json(d / "cables" / "routes.json")
        low = min(
            k["surface_margin_lower_bound_for_polylines"]
            for k in paths["pairs"].values()
        )
        r.note(
            f"仅三条假设外径 {paths['assumed_diameter']:.1f} mm 的自由线段，共 {paths['independent_relative_cases']} 个相对姿态，线间下界 {low:.3f} mm。未计入插头、刚体、分支和受力。"
        )
        src = Path(os.environ.get("DUCK_ORIG", str(PRIVATE / "v234")))
        if not src.is_dir():
            raise Hold("找不到原版模型目录。可保留上述线间复算，四件几何未验证。", 1)
        call("tools/build_service_parts.py", src, d / "parts")
        g = file_json(d / "parts" / "report.json")
        n = sum(v["samples"] for v in g["s06_plate_lands"].values())
        r.note(
            f"四件几何重建。{len(g['probe_overlap_mm3'])} 项量规，S06 的 {len(g['s06_plate_lands'])} 个座位共 {n} 处厚度取样。不核对实际打印件与螺纹。勿据此重新打印。"
        )
    elif task == "bus":
        call("tools/first_read.py", "--self-test")
        r.note("仅 Linux 虚拟串口。核对两种协议的 writes 均为 0。")
    elif task == "axis":
        call("tools/axis_rehearsal.py", "--out", d / "axis")
        call("tools/two_point.py", "demo", "--out", d / "pair")
        r.note("打开 axis/index.html 和 pair/index.html。合成数据不得抄入实物表。")
    elif task == "safe":
        call("edge/test_safety.py", "--out", d / "stops.json")
        call("edge/test_tasks.py", "--out", d / "tasks.json")
        call("timing/experiment.py", "--out", d / "timing")
        checks = file_json(d / "stops.json")
        tasks = file_json(d / "tasks.json")
        groups = file_json(d / "timing" / "summary.json")
        r.note(
            f"停止测试 {checks['named_checks']} 项，匹配 {checks['all_pass']}，任务测试匹配 {tasks['passed']}/{tasks['test_cases']}，离散时序试验 {sum(g['seeds'] for g in groups.values())} 次。"
        )
        if not checks["all_pass"] or tasks["passed"] != tasks["test_cases"]:
            raise Hold("故障演练与预期不符。")
    elif task == "sensors":
        call("s6/cli_flow_test.py", d, limit=190)
        files = list(d.glob("S6_DEMO_*.zip"))
        if len(files) != 1:
            raise Hold("缺少唯一模拟包。")
        package = files[0]
        _, reason = call("s6/back.py", package, "--out", d / "reject", allowed=(2,))
        if (
            "DEMO" not in reason
            and "fixture" not in reason.lower()
            and "合成" not in reason
            and "模拟" not in reason
        ):
            raise Hold("拒收原因与预期不符。")
        call("s6/back.py", "--test-fixture", package, "--out", d / "mock")
        _, reason = call("tools/review_s6.py", d / "mock" / "review.json", allowed=(2,))
        if "STOP" not in reason:
            raise Hold("模拟包未被拒收。")
        r.note("第 2、4 个子命令应返回 2。两次拦截都符合预期。以下只使用模拟静置数据。")
        for algo in ("guarded", "trim"):
            call(
                "s6/gyro_study.py",
                package,
                "--test-fixture",
                "--axes=x,y,z",
                "--mode",
                algo,
                "--terrain",
                "pulse",
                "--out",
                d / algo,
            )
            gyro_summary(r, d / algo)
    elif task == "walk":
        folders = []
        for mode in ("archive", "nominal", "guarded", "trim"):
            folder = d / mode
            folders.append(folder)
            code, _ = call(
                "-m", "sim.study", "--mode", mode, "--out", folder, allowed=(0, 2)
            )
            for area in ("level", "pulse", "strip"):
                result = file_json(folder / area / "result.json")
                stats = result["outcome"]
                if (mode == "archive" and not result["comparison"]["match"]) or stats[
                    "warnings"
                ]:
                    raise Hold("历史对照失配或仿真告警。")
                r.note(
                    f"{mode} · {area} | 落脚 {len(stats['landings'])} 次，扭转 {stats['peak_twist_deg']:.3f}°，筛查 {stats['all_listed_checks']}。"
                )
            if code:
                r.note("有仿真提前退出，核对 stop_s。")
        call("tools/gait_view.py", *reversed(folders), "--out", d / "gait.html")
        r.note("打开 gait.html 逐落脚查看。模型未复现 R2 上身与实际电源。")
    elif task == "stress":
        call(
            "-m",
            "sim.sweep",
            "--workers",
            min(8, a.workers),
            "--out",
            d / "sweep",
            limit=900,
        )
        call(
            "-m",
            "tools.check_loaded_f00",
            "--stop-window",
            "--workers",
            a.workers,
            "--out",
            d / "brake",
            limit=900,
        )
        call(
            "-m",
            "tools.check_loaded_f00",
            "--mass-g",
            "2844.214718267",
            "--out",
            d / "extra",
        )
        describe_load(r, d / "extra")
        r.note(
            "最后三行是上身假设增加 20 g 的示例。另查 sweep/sensitivity.csv 及 brake/stop_window.json，收步不等于急停。"
        )
    elif task == "matrix":
        call(
            "-m",
            "tools.check_loaded_f00",
            "--matrix",
            "--compare",
            "--workers",
            a.workers,
            "--out",
            d / "grid",
            limit=3600,
        )
        describe_load(r, d / "grid")
    elif task in ("candidate", "holdout", "brake", "inertia"):
        suite = {"candidate": "core", "brake": "window"}.get(task, task)
        base = d / suite
        call(
            "tools/gait_candidate.py",
            "--suite",
            suite,
            "--workers",
            min(a.workers, 8),
            "--out",
            base,
            limit=3600,
        )
        report = file_json(base / "summary.json")
        if (
            report["source"] != "offline_simulation"
            or report["hardware_output"] is not False
        ):
            raise Hold("结果来源与预期不符。")
        if task == "candidate":
            folders = [
                base / m
                for m in ("protected", "candidate", "settle", "trim", "nominal")
            ]
            call("tools/gait_view.py", *folders, "--out", d / "compare.html")
            r.note(
                "打开 compare.html。四步定时对照不带原有提前收步保护，只能在仿真中比较。"
            )
        for mode, s in report["summary"].items():
            r.note(
                f"{mode} | 四步七项 {s['four_step_pass']}/{s['total']}，两步末段平稳 {s['two_step_quiet']}，有饱和 {s['saturated']}，提前退出 {s['early_exit']}。合并短暂接触间断后扭转超线 {s['joined_over']}。"
            )
        r.note(
            "两步末段是额外观察项。停止请求试验请核对各条指令后位移和落脚次数，不能以通过四步代替。"
        )
    elif task == "veto":
        workers = min(a.workers, 8)
        call(
            "tools/gyro_match.py",
            "--suite",
            "bank",
            "--workers",
            workers,
            "--out",
            d / "bank",
            limit=3600,
        )
        for suite in ("regression", "final"):
            call(
                "tools/gyro_veto.py",
                "--suite",
                suite,
                "--bank",
                d / "bank",
                "--workers",
                workers,
                "--out",
                d / suite,
                limit=3600,
            )
            info = file_json(d / suite / "summary.json")
            if (
                info["hardware_output"] is not False
                or info["source"] != "offline_simulation"
            ):
                raise Hold("仿真结果来源异常。")
            for terrain in ("level", "pulse", "strip"):
                for mode in ("static", "matched", "veto"):
                    sub = [
                        s["modes"][mode]
                        for s in info["records"]
                        if s["case"]["terrain"] == terrain
                    ]
                    planned = [x["switch"]["planned_steps"] for x in sub]
                    passed = sum(x["checks_pass"] for x in sub)
                    sat = sum(x["saturation_substeps"] > 0 for x in sub)
                    r.note(
                        f"{suite} · {terrain} · {mode} | 两步 {planned.count(2)}，三步 {planned.count(3)}，四步 {planned.count(4)}，四步合格 {passed}/{len(sub)}，有饱和 {sat}。"
                    )
        r.note("两步、三步计划只算提前收步。人工比对上一轮超限负例与本轮代价。")
    elif task == "match":
        for suite in ("bank", "development", "holdout"):
            args = [] if suite == "bank" else ["--bank", d / "bank"]
            call(
                "tools/gyro_match.py",
                "--suite",
                suite,
                *args,
                "--workers",
                min(a.workers, 8),
                "--out",
                d / suite,
                limit=3600,
            )
            if not args:
                continue
            info = file_json(d / suite / "summary.json")
            if (
                info["hardware_output"] is not False
                or info["source"] != "offline_simulation"
            ):
                raise Hold("仿真结果来源异常。")
            tests = info["records"]
            for terrain in ("level", "pulse", "strip"):
                for mode in ("static", "matched"):
                    sub = [
                        s["modes"][mode]
                        for s in tests
                        if s["case"]["terrain"] == terrain
                    ]
                    stops = sum(x["switch"]["planned_steps"] < 4 for x in sub)
                    passed = sum(x["checks_pass"] for x in sub)
                    r.note(
                        f"{suite} · {terrain} · {mode} | 共 {len(sub)}，提前收步 {stops}，四步合格 {passed}。"
                    )
            for row in tests:
                x, y = row["modes"]["static"], row["modes"]["matched"]
                if (
                    x["switch"]["planned_steps"] < 4
                    and y["switch"]["planned_steps"] == 4
                    and not y["checks_pass"]
                ):
                    r.note(
                        f"注意 | 原先收步、改后未收且四步未过。{row['case']}，扭转 {y['peak_twist_deg']}°。"
                    )
        r.note("只测试离线平地库。真正需要刹停时能否及时响应需另证，不替换保守方式。")
    elif task == "late":
        for suite in ("core", "holdout", "development"):
            base = d / suite
            call(
                "tools/late_settle.py",
                "--suite",
                suite,
                "--workers",
                min(a.workers, 8),
                "--out",
                base,
                limit=2400,
            )
            summary = file_json(base / "summary.json")
            if (
                summary["source"] != "offline_simulation"
                or summary["hardware_output"] is not False
            ):
                raise Hold("结果来源与预期不符。")
            r.note(
                f"{suite} | 三步诊断 {summary['three_step_diagnostic']}/{summary['tried_third']}。无请求或落在窗口之外的试验不计入分母。"
            )
        call("tools/gait_view.py", d / "core" / "third", "--out", d / "stop.html")
        r.note(
            "打开 stop.html 检查给定时间请求后的剩余落脚与左右脚载荷。收步需要时间，不能用于替代急停。"
        )
    elif task == "intent":
        call("tools/intent_lab.py", "--out", d / "replay")
        r.note(
            "打开 replay/index.html，从检查七号开始。输入和时间为合成场景。红色停止只影响页面。"
        )
    elif task == "target":
        call("tools/camera_check.py", "--demo", "--out", d / "paper")
        info = file_json(d / "paper" / "quality.json")
        if (
            info["status"] != "DEMO_OK"
            or info["tag07_hits"] != 18
            or info["skipped_driver_buffers"] != 2
        ):
            raise Hold("合成相机和预期不符。")
        r.note(
            "演练 24 帧，18 帧唯一检出七号，另 6 帧是反例，模拟缺号 2。可打印 paper/tag07_A4.svg，核对黑边 80 mm。"
        )
    elif task == "interlock":
        call("tools/interlock.py", "--out", d / "audit")
        data = file_json(d / "audit" / "report.json")
        if (
            not data["all_match"]
            or data["authorizes_motion"] is not False
            or data["device_access"] is not False
        ):
            raise Hold("离线诊断未通过。")
        r.note(
            f"打开 audit/index.html 对比 {len(data['cases'])} 个合成场景，第 3 帧故障后保持锁定。无任何实物指令。"
        )
    elif task == "vision":
        call("jetson/station_cards.py", "--out", d / "cards")
        call("jetson/rehearse.py", "--out", d / "inspection")
        call("jetson/test_live_path.py", "--out", d / "watch.json")
        checks = file_json(d / "inspection" / "checks.json")
        if not checks["all_pass"]:
            raise Hold("巡检回放失败。")
        r.note(
            f"几何画面与合成反馈，共 {len(checks['checks'])} 项巡检检查。不得用作实物识别率。"
        )
    elif task == "gpu":
        assets = Path(os.environ.get("DUCK_IMAGES", str(PRIVATE / "photos")))
        call(
            "tools/photo_lab.py",
            "--device",
            "cuda",
            "--positions",
            "32",
            "--weight",
            assets / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
            "--scene",
            assets / "bus.jpg",
            "--group",
            assets / "zidane.jpg",
            "--out",
            d / "cuda",
            limit=600,
        )
        data = file_json(d / "cuda" / "photo.json")
        r.note(
            f"同一裁剪图的 {data['grid_frames']} 个变体选中 {data['grid_selected']} 次。计时 {data['measurements']} 次，P95 {data['p95_ms']} ms。不能推断实机表现。"
        )
    elif task == "verify":
        call("tools/verify.py", "--full", "--timed-s6", limit=1800)
    else:
        measurements(a, r)


def gyro_summary(r, folder):
    data = file_json(folder / "summary.json")
    for key in ("control", "stationary_residual"):
        stats = data[key]["outcome"]
        r.note(
            f"{folder.name} · {key} | 落脚 {len(stats['landings'])} 次，扭转 {stats['peak_twist_deg']:.3f}°，筛查 {stats['all_listed_checks']}。"
        )


def measurements(a, r):
    task = a.task
    d = r.dest
    call = r.call
    if task == "axes":
        call("bench/check_axes.py", PRIVATE / "axes.csv")
        r.note("只查表格逻辑，非实物轴许可。")
    elif task == "d3":
        call("tools/inspect_d3.py", "--check", PRIVATE / "d3.csv")
        r.note("只能复核记录，仍需复核实物端子和功率路径。")
    elif task == "two":
        call("tools/two_point.py", "check", PRIVATE / "two.csv", "--out", d / "pair")
    elif task == "steps":
        _, data = call("tools/step_log.py", "--check", PRIVATE / "feet01.csv", "--json")
        result = json.loads(data)
        r.note(
            result["result"] + " · 只看录像可见的四步。请展开第 1 份记录核对各步区间。"
        )
        call("tools/step_log.py", "--check", PRIVATE / "feet01.csv")
        if result["result"] != "WITHIN_VISIBLE":
            raise Hold("录像项目未确认达标。", 1)
    elif task in ("mass", "com", "load"):
        mode = "four" if task == "com" else "single"
        src = PRIVATE / ("com01.csv" if task == "com" else "mass01.csv")
        call("tools/weigh_in.py", src, "--out", d / "mass.json")
        rec = file_json(d / "mass.json")
        if rec["mode"] != mode or rec["status"] != "RECORDED":
            raise Hold("称量条件未通过。检查两张表的用途和采样。")
        r.note(f"三次平均 {rec['mean_g']:.2f} g。仅登记。")
        if task == "load":
            call(
                "-m",
                "tools.check_loaded_f00",
                "--mass-g",
                rec["mean_g"],
                "--compare",
                "--out",
                d / "load",
            )
            describe_load(r, d / "load")
    elif task in ("review", "noise"):
        rc = 0
        paths = []
        for j in ("imu01", "imu02"):
            call("s6/back.py", PRIVATE / (j + ".zip"), "--out", d / j)
            paths.append(d / j / "review.json")
            code, _ = call("tools/review_s6.py", paths[-1], allowed=(0, 1))
            rc = max(rc, code)
        code, _ = call("tools/compare_imu.py", *paths, allowed=(0, 1))
        if rc or code:
            raise Hold("RECHECK | 记录保留复查，停止进一步计算。", 1)
        r.note("两次静置数据可交人工复核。仍需检查三轴安装方向。")
        if task == "noise":
            for j in ("imu01", "imu02"):
                call(
                    "s6/gyro_study.py",
                    PRIVATE / (j + ".zip"),
                    "--axes=" + a.axes,
                    "--mode",
                    "trim",
                    "--terrain",
                    "pulse",
                    "--out",
                    d / ("pulse_" + j),
                )
                gyro_summary(r, d / ("pulse_" + j))
    else:
        raise Hold("未知任务。")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=TASKS, nargs="?")
    ap.add_argument(
        "--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2))
    )
    ap.add_argument("--axes", help="verified signed permutation for front,left,up")
    a = ap.parse_args(argv)
    if not a.task:
        print("离线工具 · 选择一个项目。Python 3.10 或更新版本。")
        for k, v in TASKS.items():
            print(f"{k:<9}", v)
        return 0
    if not 1 <= a.workers <= 16 or (
        a.axes is not None and a.task not in ("noise", "combine")
    ):
        ap.error("并发 1..16。仅 noise、combine 接受 --axes。")
    if a.task in ("noise", "combine") and not (
        a.axes and re.fullmatch(r"-?[xyz],-?[xyz],-?[xyz]", a.axes)
    ):
        ap.error("必须核对前、左、上三个方向，再用 --axes=实际带符号轴序。")
    if not __debug__:
        ap.error("关闭优化模式以保留离线测试。")
    if a.task == "prep":
        try:
            prep(PRIVATE)
            return 0
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            print("未完成空表创建", e)
            return 2
    if a.task == "desk":
        from tools import desk_review

        folder = PRIVATE / ("desk_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        rc = desk_review.main(["--root", str(ROOT), "--out", str(folder)])
        if rc in (0, 1):
            print("报告", (folder / "index.html").relative_to(ROOT))
        return rc
    if a.task == "dossier":
        from tools import crosscheck

        folder = PRIVATE / ("dossier_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        rc = crosscheck.main(["--root", str(PRIVATE), "--out", str(folder)])
        if rc in (0, 1):
            print("报告", (folder / "index.html").relative_to(ROOT))
        return rc
    folder = (PRIVATE / "reports" if a.task in LOCAL else ROOT / "runs") / (
        a.task + "_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    r = Run(a.task, folder)
    try:
        evaluate(a, r)
    except Hold as exc:
        r.finish(str(exc), exc.code)
        return exc.code
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        r.finish("STOP | 本轮中断。" + str(exc), 2)
        return 2
    r.finish("OFFLINE_DONE | 本次处理完成，须查看结果中的失败项。", 0)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
