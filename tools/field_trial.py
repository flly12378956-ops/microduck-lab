"""Compare F00 mass and two stationary S6 residuals, offline only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# The existing S6 CLI modules use local imports. Never import from a capture.
sys.path[:0] = [str(ROOT), str(ROOT / "s6")]
import back  # noqa: E402
import duck  # noqa: E402
import gyro_study  # noqa: E402
from tools import compare_imu, review_s6, weigh_in  # noqa: E402

NAMES = ("mass01.csv", "imu01.zip", "imu02.zip")
SEEDS = (1234, 2309)
LABELS = {"level": "平地", "pulse": "W28", "strip": "低摩擦带"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def plain(path):
    return not path.is_symlink() and not getattr(path, "is_junction", lambda: False)()


def locations(root, axes, out, demo):
    """Direct child or the specific weekend report directory, never a link."""
    base = ROOT / ("runs" if demo else "private")
    require(plain(base) and base.resolve() == base, "工作目录不能是链接。")
    require(not base.exists() or base.is_dir(), "工作目录异常。")
    out = out.absolute()
    wrapper = base if demo else base / "reports"
    task = "trial" if demo else "combine"
    grouped = (
        out.name == "joint"
        and out.parent.parent == wrapper
        and re.fullmatch(task + r"_[0-9]{8}_[0-9]{6}_[0-9]{6}", out.parent.name)
        and all(
            plain(p) and p.is_dir() and p.resolve() == p for p in (wrapper, out.parent)
        )
    )
    require(
        (out.parent == base or grouped)
        and out.name not in ("", ".", "..", *NAMES)
        and plain(out)
        and not out.exists(),
        "请在 " + base.name + "/ 下选择未使用的一级子目录，禁止链接和覆盖。",
    )
    if demo:
        require(root is None and axes is None, "练习不能指定实测输入或轴向。")
    else:
        require(
            root is not None and root.absolute() == base and base.is_dir(),
            "请在仓库根目录使用 --root private。",
        )
        require(axes is not None, "缺少已核实的 --axes=前,左,上，不能默认轴向。")
        back.axes(axes)
    return base, out


def source_hashes(folder):
    hashes = {}
    for name, limit in zip(NAMES, (65536, 24 * 1024**2, 24 * 1024**2)):
        path = folder / name
        require(
            plain(path) and path.is_file() and 0 < path.stat().st_size <= limit,
            f"缺少正常文件 {name}，或大小异常。请勿用链接。",
        )
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    require(hashes[NAMES[1]] != hashes[NAMES[2]], "两轮 ZIP 完全相同。请独立重采。")
    return hashes


def mass_input(path):
    weight = weigh_in.measure(*weigh_in.read_sheet(path))
    require(
        weight["source"] == "unverified_manual"
        and weight["status"] == "RECORDED"
        and not weight["notes"],
        "称重复查未通过。请先运行 weigh_in.py 逐项检查。",
    )
    require(
        1800 <= weight["mean_g"] <= 4000,
        "质量超出 F00 本轮假设范围 1800–4000 g，请勿裁剪数值。",
    )
    return weight


def capture(path, folder, orient, weight):
    raw = back.readzip(path)
    # Check original metadata before parsing it twice and comparing both outputs.
    json.loads(raw["report.json"], object_pairs_hook=review_s6.unique_keys)
    report, data = back.validation(raw)
    require(
        report["source"] == "jetson-i2c" and report["mode"] == "fifo" and data,
        "仅支持默认 FIFO 的两轮独立静置原包。",
    )
    require(
        raw.get("README.txt", b"").startswith("Microduck S6 · jetson-i2c\n".encode()),
        "原包缺少一致的 S6 实测来源说明。请按原样复制 ZIP。",
    )
    declared = report["mass_g"]
    if declared is not None:
        margin = weight["display_increment_g"] * (4 if weight["mode"] == "four" else 1)
        require(
            abs(review_s6.number(declared) - weight["mean_g"]) <= margin + 1e-8,
            "ZIP 中可选的整机质量与三轮称量均值不符。请核对是否同配置。",
        )
    folder.mkdir()
    review_file = folder / "review.json"
    review_file.write_bytes(raw["report.json"])
    (folder / "imu_estimated.csv").write_bytes(data)
    trace, info = gyro_study.extract(path, orient, False)
    require(
        info["capture_source"] == "jetson-i2c"
        and info["estimate_sha256"] == hashlib.sha256(data).hexdigest(),
        "交叉复算来源或时序不一致，请检查输入。",
    )
    return trace, info, review_file


def prepare(base, temp, axes, demo):
    traces, details = {}, {}
    orient = back.axes("x,y,z" if demo else axes)
    if demo:
        from test_duck import fixture

        weight = weigh_in.measure("single", [1], [(2850,), (2851,), (2850,)], demo=True)
        for name, seed in zip("AB", SEEDS):
            path, _ = fixture(temp / name, seed=seed)
            traces[name], details[name] = gyro_study.extract(path, orient, True)
            require(
                details[name]["capture_source"] == "fixture", "演示只接受合成数据。"
            )
        return (
            weight,
            traces,
            {
                "demo_seeds": SEEDS,
                "independent_capture_check": "not_applicable",
                "residuals": details,
            },
        )
    hashes = source_hashes(base)
    weight = mass_input(base / NAMES[0])
    reviews = []
    for label, name in zip("AB", NAMES[1:]):
        traces[label], details[label], review_file = capture(
            base / name, temp / label, orient, weight
        )
        reviews.append(review_file)
    # compare() calls review_s6.inspect_report for both raw-derived report/trace pairs.
    _, notes = compare_imu.compare(*reviews)
    require(not notes, "两轮复核有疑点，请复查后重采。\n" + "\n".join(notes))
    require(source_hashes(base) == hashes, "复算期间源文件发生变化。")
    return (
        weight,
        traces,
        {
            "sha256": hashes,
            "independent_capture_check": "format_and_consistency_only",
            "residuals": details,
        },
    )


def simulate(job):
    from sim import plant
    from sim.controller import BranchGuard
    from tools import check_loaded_f00 as loaded

    mass_case, mass_g, residual, trace, terrain, reference = job
    m = loaded.inertial_variant(mass_g - loaded.BASE_MASS_G, (0, 0, 0))
    guard = BranchGuard(m, reference, trim=True)
    with patch.object(plant, "model", return_value=m):
        result = plant.run(terrain, feedback=guard, gyro_trace=trace)
    require(
        math.isclose(result.mass * 1000, mass_g, abs_tol=1e-6), "仿真质量与请求不一致。"
    )
    # At t=0 the same reset velocity is used for every inertial variant.
    initial_noise = 0.0 if trace is None else trace[0]
    require(
        plant.np.allclose(
            result.gyro[0], reference[0] + initial_noise, rtol=0, atol=1e-10
        ),
        "首拍角速度与指定注入不一致。",
    )
    return dict(
        feedback_sha256=hashlib.sha256(result.gyro.astype("<f8").tobytes()).hexdigest(),
        mass_case=mass_case,
        mass_g=mass_g,
        residual=residual,
        terrain=terrain,
        **loaded.describe(result, guard, m),
    )


def matrix(weight, traces, workers):
    from sim import plant, study
    from tools import check_loaded_f00 as loaded

    flat = plant.run("level")
    match = study.compare_archive(flat, "level")
    require(
        match["match"] and flat.stop_time is None and not flat.warnings,
        "公版平地轨迹与原档不一致。请先核对仓库版本和仿真环境。",
    )
    masses = {"stock": loaded.BASE_MASS_G, "input": weight["mean_g"]}
    jobs = [
        (name, mass, noise, source, terrain, flat.gyro)
        for terrain in loaded.TERRAIN
        for name, mass in masses.items()
        for noise, source in (("none", None), ("A", traces["A"]), ("B", traces["B"]))
    ]
    if workers == 1:
        rows = list(map(simulate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(simulate, jobs))
    return dict(
        stock_mass_g=loaded.BASE_MASS_G,
        applied_trunk_delta_g=masses["input"] - masses["stock"],
        archive_check=match,
        controller="trim",
        reference="stock_level",
        hardware_output=False,
        hardware_validated=False,
        motion_permitted=False,
        measured_servo_delay_ms=None,
        fixed_upper_body=True,
        model_sha256=hashlib.sha256(
            (plant.ROOT / "models/f00.xml").read_bytes()
        ).hexdigest(),
        python=sys.version.split()[0],
        mujoco=plant.mj.__version__,
        numpy=plant.np.__version__,
        workers=workers,
        rows=rows,
    )


def readout(report):
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    def sequence(values):
        return " / ".join(str(round(v, 3)) for v in values) or "—"

    lines = [
        "# F00 离线联合对照",
        "",
        "**全为合成练习，禁止记作实测。虚拟时钟刻意产生迟到，保留了 FIFO 警告。实测模式会拒绝这类输入。**"
        if report["demo"]
        else "**手填质量和两份静置包的一致性检查通过。无法认证实物或文件来源。**",
        "",
        f"固定上身原质量 {report['stock_mass_g']:.3f} g，输入均值 {report['weight']['mean_g']:.3f} g。"
        f"将差值 {report['applied_trunk_delta_g']:+.3f} g 全部分配给上身。未测真实重心与舵机延迟。",
        "",
        "每个地面先看两条「无」行，再在相同质量下逐一比较 A、B。停算是仿真越界时间，"
        "收步分支是控制器选择，尾静只查最后 1 秒。三者分开看。横线表示未发生或无数据。",
        "",
        "| 地面 | 质量 | 残余 | 分支 | 触发 ms | 落地 | 每步 mm | 间隔 ms | 扭转 ° | 滑移 mm | 饱和子步 | 停算 s | 尾静 | 七项全过 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["rows"]:
        tail = row["rest_tail"]
        cols = (
            LABELS[row["terrain"]],
            "原" if row["mass_case"] == "stock" else "输入",
            "无" if row["residual"] == "none" else row["residual"],
            (
                "错过"
                if row["guard"]["too_late"]
                else row["guard"]["branch"] or "原轨迹"
            ),
            str(row["guard"]["trigger_ms"])
            if row["guard"]["trigger_ms"] is not None
            else "—",
            row["sides"] or "—",
            sequence(row["steps_mm"]),
            sequence(row["intervals_ms"]),
            fmt(row["peak_twist_deg"]),
            fmt(row["peak_slip_mm"]),
            str(row["saturation_substeps"]),
            fmt(row["stop_s"]),
            ("—" if tail is None else "是" if tail["quiet_diagnostic"] else "否"),
            "是" if row["checks_pass"] else "否",
        )
        lines.append("| " + " | ".join(cols) + " |")
    lines.extend(
        [
            "",
            "具体失败项见 report.json 的 rows[].failed。四步、尾静与连续步行分别判读。"
            "此表只供模型敏感性分析，不能证明实机 R2 通过或作为解除运动限制的依据。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="只读离线复算 F00 质量与两轮 S6 静置扰动。", allow_abbrev=False
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--demo", action="store_true", help="只用两个虚拟传感器和练习质量。"
    )
    group.add_argument(
        "--root",
        type=Path,
        help="实测只读 private 下 mass01.csv、imu01.zip 和 imu02.zip。",
    )
    parser.add_argument(
        "--axes", help="实测必填，按机身前、左、上方向写已确认的传感器轴。"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="新目录，练习在 runs/，实测在 private/。",
    )
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    args = parser.parse_args(argv)
    try:
        require(__debug__, "请使用默认 Python，不能禁用断言。")
        base, out = locations(args.root, args.axes, args.out, args.demo)
        if args.demo:
            base.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=base, prefix=".field-check-") as tmp:
            weight, traces, evidence = prepare(base, Path(tmp), args.axes, args.demo)
        print(
            "合成练习" if args.demo else "两轮格式与一致性复核通过",
            "· 开始 18 组 F00 离线复算，无设备输出。",
            flush=True,
        )
        report = dict(
            demo=args.demo,
            source="synthetic_demo" if args.demo else "manual_and_s6_format_checked",
            axes=args.axes or "x,y,z",
            weight=weight,
            inputs=evidence,
            **matrix(weight, traces, args.workers),
        )
        if not args.demo:
            require(
                source_hashes(base) == evidence["sha256"],
                "计算期间输入变化，请保留原始记录后重新复算。",
            )
        summary = readout(report)
        raw = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        out.mkdir(exist_ok=False)
        with (out / "readout.md").open("x", encoding="utf8") as stream:
            stream.write(summary)
        with (out / "report.json").open("x", encoding="utf8") as stream:
            stream.write(raw)
        n = sum(row["checks_pass"] for row in report["rows"])
        print(
            f"复算完成，模型七项全过 {n}/18。请打开 readout.md 和 report.json。任何结果均不授权实机运动。"
        )
        return 0
    except ImportError as e:
        print(
            f"STOP  缺少仿真依赖，请按 requirements-lab.txt 核对环境。{e.name}",
            file=sys.stderr,
        )
    except (ValueError, duck.Stop, argparse.ArgumentTypeError) as e:
        print(f"STOP  拒绝本轮复算。{e}", file=sys.stderr)
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        ArithmeticError,
        RuntimeError,
        AssertionError,
        OSError,
        zipfile.BadZipFile,
        csv.Error,
        EOFError,
    ) as e:
        print(
            f"STOP  复算未完成。核对原包完整性、版本和文件权限。{type(e).__name__}",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
