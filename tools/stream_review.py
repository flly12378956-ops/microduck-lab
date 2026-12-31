"""Offline recheck from manifest, raw values, transitions and receipt schedule."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import stride_stream as stream, stride_routes as routes
from sim import stride_stops as stops, stride_score as score, stride_plans as plans
from tools import (
    stream_sources,
    stream_trial as trial,
    stride_trial as protocol,
    stride_review as reader,
)

require = reader.require


def forward_check(sw, samples, *, policy="s42", caution=False):
    """Check the 4.33 s causal extrapolation veto, including missing checks."""
    alarm, reason = sw["trigger_ms"], sw["reason"]
    x = sw["longitudinal_mm"]
    if caution:
        from sim import stride_caution as guard

        require(policy == "m26", "caution requires M26")
        if reason == guard.FRONT:
            require(
                alarm == 4330
                and sw["evidence_ms"] == 4320
                and x is not None
                and guard.forward(sw["support_estimate"][0], x),
                "wrong combined forward check",
            )
    expected = samples > 433 and (
        alarm is None
        or alarm > 4330
        or reason == "longitudinal_fit"
        or (caution and reason == guard.FRONT)
    )
    require((x is not None) == expected, "longitudinal check missing or spurious")
    if x is not None:
        require(type(x) in (int, float) and np.isfinite(x), "longitudinal diagnostic")
    require(policy in trial.LOCAL, "unrecognized longitudinal policy")
    limit = 1.0 if policy == "s42" else 0.8
    refused = x is not None and abs(x) > limit
    require(
        (reason == "longitudinal_fit") == refused
        and (not refused or (alarm == 4330 and sw["evidence_ms"] == 4315)),
        "longitudinal trigger",
    )


def releases(job, t, relay_kind):
    schedule = stream.delivery(job)
    if relay_kind is None:
        require("relay" not in t, "unexpected receiver")
    else:
        from sim import stride_relay

        schedule, proof = stride_relay.timeline(schedule, relay_kind)
        require(protocol.pack(proof) == protocol.pack(t.get("relay")), "receiver proof")
    require(
        sha256(schedule.astype("<i8").tobytes()).hexdigest() == t["delivery_sha"],
        "wrong schedule",
    )
    return schedule


def chronology(job, policy, v, t, *, relay_kind=None, caution=False):
    sw = v["switch"]
    n, alarm = sw["planned_steps"], sw["trigger_ms"]
    finish = policy in trial.SUPPORT and v["stop_s"] is None
    schedule = releases(job, t, relay_kind)
    require(
        type(n) is int and type(v["samples"]) is int and 0 < v["samples"] <= 1400,
        "invalid count",
    )
    if policy not in trial.OPEN:
        require(
            sw["issued"] == v["samples"]
            and 0 <= sw["max_sample_age_ms"] <= 10
            and 1 <= sw["queue_depth"] <= 3,
            "receiver mismatch",
        )
        count = 2 * v["samples"] - int(v["stop_s"] is not None)
        consumed = count
        horizon = 14000 if finish else 5 * (count - 1)
        while consumed and job.channel.ready(consumed - 1) > horizon:
            consumed -= 1
        require(
            sw["generated_samples"] == count and sw["consumed_samples"] == consumed,
            "premature delivery",
        )
        require((alarm is None) == (sw["evidence_ms"] is None), "alarm evidence")
    target = None
    expected = 12
    if alarm is not None:
        require(
            policy not in trial.OPEN
            and type(alarm) is int
            and alarm % 10 == 0
            and (
                0 <= alarm < v["samples"] * 10
                or (alarm == 14000 and finish and sw["reason"] == "streak")
            ),
            "bad alarm",
        )
        ev = sw["evidence_ms"]
        require(
            type(ev) is int
            and ev % 5 == 0
            and 0 <= ev <= alarm
            and job.channel.ready(ev // 5) <= alarm,
            "early read",
        )
        if sw["reason"] == "streak":
            require(
                alarm == (job.channel.ready(ev // 5) + 9) // 10 * 10, "stale choice"
            )
        if alarm < 14000:
            if caution:
                from sim import stride_caution

                require(policy == "m26", "wrong guard reference")
                expected, target = stride_caution.choice(alarm // 10)
            elif policy == "m26":
                from sim import stride_focus

                expected, target = stride_focus.choice(alarm // 10)
            elif policy == "m25":
                from sim import stride_trim

                expected, target = stride_trim.choice(alarm // 10)
            elif policy == "m24":
                from sim import stride_posture

                expected, target = stride_posture.choice(alarm // 10)
            elif policy == "m23":
                from sim import stride_extension

                expected, target = stride_extension.choice(alarm // 10)
            elif policy in trial.RELIEF:
                from sim import stride_relief

                expected, target = stride_relief.choice(alarm // 10)
            elif policy in trial.BRAKE:
                from sim import stride_brake as brake

                expected, target = brake.choice(alarm // 10)
            elif policy == "m19":
                from sim import stride_opening as opening

                expected, target = opening.choice(alarm // 10)
            elif policy == "assist":
                from sim import stride_assist as assist

                expected, target = assist.choice(alarm // 10)
            elif policy == "base":
                expected, target = stops.choose("e3", alarm // 10)
            else:
                expected, target = routes.choose(trial.profile(policy), alarm // 10)
    if policy in trial.SUPPORT:
        from sim import stride_assist as assist

        predicted = sw["support_estimate"]
        if predicted is not None:
            require(
                len(predicted) == 2 and all(np.isfinite(predicted)),
                "support diagnostics",
            )
        refused = predicted is not None and any(
            abs(i) > d for i, d in zip(predicted, assist.BOUNDS, strict=True)
        )
        require(
            (sw["reason"] == "support_fit") == refused
            and (not refused or (alarm == 2500 and sw["evidence_ms"] == 2485)),
            "support trigger",
        )
    if policy in trial.LOCAL:
        forward_check(sw, v["samples"], policy=policy, caution=caution)
    rescue = policy == "assist" and alarm is not None and 5220 <= alarm <= 5390
    require(sw.get("late_recovery", False) is rescue, "recovery flag")
    require(
        n == expected
        and sw["switched"] is (target is not None)
        and sw["too_late"] is (target is None and alarm is not None),
        "missed branch",
    )
    walk = trial.reference(policy)
    if target is None:
        fork = sent = None
        target = walk
    else:
        fork, sent = plans.first(target, walk)
    require(sw["fork_ms"] == fork and sw["tick_fork_ms"] == sent, "wrong branch")
    command = target[: v["samples"]]
    require(plans.digest(command) == t["commands_sha"], "wrong commands")
    first, whole = plans.first(command, walk)
    require(
        v["first_changed_goal_ms"] == whole and v["first_float_goal_ms"] == first,
        "changed goals",
    )
    end = v["samples"] * 10 if v["stop_s"] is None else 1000 * v["stop_s"]

    def when(value):
        if value is not None:
            d = int(schedule[value // 10])
            if d < end:
                return d
        return None

    applied = when(whole)
    require(
        v["first_float_applied_ms"] == when(first) and v["first_applied_ms"] == applied,
        "wrong arrival",
    )
    errors = []
    if sw["too_late"]:
        errors.append("unhandled_request")
    if rescue and v["later_landings"]:
        errors.append("late_landing")
    if sw["switched"] and (
        first != fork or whole != sent or applied is None or first < alarm + 20
    ):
        errors.append("transition")
    min_load = v["after_hold_min_N"]
    if n == 0 and (min_load is None or min_load <= 1):
        errors.append("hold_load")
    if n != 0:
        require(min_load is None, "unexpected hold")
    return errors


def describe(job, policy, record, *, relay_kind=None, caution=False):
    v, t = record["metrics"], record["telemetry"]
    require(
        record["id"] == stream.identity(job)
        and protocol.pack(record["job"]) == protocol.pack(asdict(job))
        and record["hardware_output"] is False
        and v["hardware_output"] is False
        and v["requested"] == 12
        and v["protected"] is (policy not in trial.OPEN),
        "input mismatch",
    )
    require(
        protocol.pack(t["static"]) == protocol.pack(asdict(stream.signals(job).stats)),
        "calibration mismatch",
    )
    steps = v["landings"]
    dist = v["landing_exact_mm"]
    times = [x["ms"] for x in steps]
    require(
        all(type(k) is int and 0 <= k < 14000 for k in times)
        and v["sides"] == "".join(x["side"] for x in steps)
        and v["steps_mm"]
        == [round(x, 5) for x in dist]
        == [x["length_mm"] for x in steps]
        and v["intervals_ms"] == [b - a for a, b in zip(times, times[1:])],
        "landing mismatch",
    )
    raw_slip = v["slip_exact_mm"]
    require(
        v["peak_slip_mm"] == (None if raw_slip is None else round(raw_slip, 6)),
        "slip mismatch",
    )
    rest = v["rest_tail"]
    if rest:
        quiet = (
            min(rest["min_load_left_N"], rest["min_load_right_N"]) > 1
            and rest["max_xy_from_first_mm"] <= 1
            and rest["peak_com_speed_mm_s"] <= 5
            and rest["tilt_span_deg"] <= 0.5
            and rest["yaw_span_deg"] <= 0.5
        )
        require(quiet is rest["quiet_diagnostic"], "tail mismatch")
    sw = v["switch"]
    alarm = sw["trigger_ms"]
    n = sw["planned_steps"]
    require(
        v["later_landings"]
        == (None if alarm is None else sum(x >= alarm for x in times)),
        "landing after trigger",
    )
    sat = v["saturation_substeps"]
    require(
        type(sat) is int and sat >= 0 and (t["first_sat_ms"] is None) == (sat == 0),
        "limit mismatch",
    )
    if caution:
        require(policy == "m26", "wrong guard reference")
    errors = chronology(job, policy, v, t, relay_kind=relay_kind, caution=caution)
    raw = score.reasons(v, n)
    require(v["duration_reasons"] == raw, "screen mismatch")
    physical = sorted(set(raw + routes.exact_errors(dist, raw_slip, n)))
    errors = sorted(set(errors + physical))
    kind = (
        "failed"
        if errors
        else "reference"
        if policy in trial.OPEN
        else "hold"
        if n == 0
        else "complete"
        if n == 12
        else "short"
    )
    applied = v["first_applied_ms"]
    require(
        v["physical_screen"] is (not physical)
        and v["extended_failures"] == errors
        and v["full_clean"] is (kind == "complete")
        and v["hold_ok"] is (kind == "hold")
        and v["branch_ok"] is (kind in ("short", "complete"))
        and record["summary"]
        == dict(outcome=kind, errors=errors, planned=n, trigger=alarm, applied=applied),
        "verdict mismatch",
    )
    r = job.run
    return dict(
        id=record["id"],
        family=job.family,
        name=f"{r.name}-{r.row}",
        condition=job.condition,
        case=r.case,
        terrain=r.case["terrain"],
        variant=job.variant,
        cluster=r.case.get("cluster"),
        sat=sat,
        drive=asdict(r.drive),
        channel=asdict(job.channel),
        jitter=job.jitter,
        outcome=kind,
        errors=errors,
        planned=n,
        physical=not physical,
        trigger=sw["reason"],
        req=alarm,
        late=sw["too_late"],
        applied=applied,
        move=v["max_post_request_xy_mm"],
        after=v["later_landings"],
        slip=[raw_slip, v["filled"]["slip_mm"]],
        dist=dist,
        intervals=v["intervals_ms"],
        land=times,
        dx=v["dx_mm"],
        dy=v["dy_mm"],
        max_tilt=v["peak_tilt_deg"],
        mass_g=t["mass_g"],
        twist=[v["peak_twist_deg"], v["joined_twist_deg"], v["filled"]["twist_deg"]],
        torque=v["peak_abs_motor_Nm"],
        demand=max(t["demand_Nm"]),
        sat_ms=t["first_sat_ms"],
    )


def same_sources(current, recorded):
    """Require the entire set. Recognize the two audited F00 checkout bytes."""
    if not isinstance(recorded, dict) or current.keys() != recorded.keys():
        return False
    if current == recorded:
        return True
    f = "tools/check_loaded_f00.py"
    allowed = (
        "206049e113a8087949f10948e26518f758d982f238402955a4a58c890713db9f",
        "935a3b316293ddee725e1bdf73b12dc94b52c241799f577eadbc4bd0abe6aeb4",
    )
    return (
        current.get(f) in allowed
        and recorded.get(f) in allowed
        and all(recorded[k] == v for k, v in current.items() if k != f)
    )


def verified(folder):
    header, raw = reader.read_log(folder)
    policy = header["policy"]
    tags, groups = header["families"], header["groups"]
    mixed = header.get("mixed_drive", False)
    expected = trial.manifest(
        policy, tags, groups, header["workers"], mixed_drive=mixed
    )
    # Match a whole archived source set. Never mix individual file overrides.
    legacy_local = ("s42", "s43")
    legacy_support = ("assist", "s40", "s40d")
    legacy_base = ("base", "bridge", "pair", "open", "s40_open", "s42_open", "s43_open")
    previous = {
        # Whole pre-M17B bundles for the two check_loaded_f00.py line endings.
        "7a6ccf91ed5c1bb4885a836c9fd4898bd7f57267c784f304b6449ead49a1f32f": legacy_local,
        "a4178944644da87ba94c887a921c3fd4cc104f4227a4190cc7a6f04aa25df97b": legacy_local,
        "ae99de92bcdb04b54e2e953c6020e0a74230df8b98e74ca7b6e4d1301ee6c56b": legacy_support,
        "a89b14b8923d1f715a21c9f23ac0d863bfb327abc72c116a97f861fb53f7f393": legacy_support,
        "83e37f53085c2af645da6ff072fc25baf8c22a0d850a22a702cb15ec28930065": legacy_base,
        "d10b1f17ce5159ed009bf8c5ebf3effc92db23eda9e3ae3162de62967f4b692b": legacy_base,
        # Whole source bundles from 956b408. The working and exported copies
        # differed only in CRLF versus LF on tools/check_loaded_f00.py.
        "6e9abcd6d6be34dd6b5a029d2d37e799e5afe91f12844fb04c62c14244a75ba4": ("s42",),
        "98bb14207f997192b900b373736e3a7f58c54368f2a8f8c3043c4c9f92d52a76": ("s42",),
        "3ed6816fb23ecfebc7f901a52e48d4edab9d908dc1bdcdcea0882c0f0de13f2f": ("base",),
        "5d9d1c63e2ccb04335eb292edb3c4b594c59a945071227aa674f56997c0b6bb1": (
            "s40",
            "s40d",
            "assist",
        ),  # 8405220
        "3b9f45bdcf49c2659f53da5aaad383a652387c5bf790be2beab4dc26006b28a8": (
            "open",
            "base",
            "bridge",
            "pair",
        ),  # 76c6043
        "b8350cf36e9a5e9bde04b1c89979ee7e3b17973bfae0e5237a56346d86c1f2f9": (
            "assist",
        ),  # 16d4602
    }
    stamp = sha256(protocol.pack(header["sources"]).encode()).hexdigest()
    # Exact source bundles predating M18. These support paired drive logs.
    before_active = {
        "f6b8c1f0ff1e0c2daabe8172e28ef09639bfd1917c900303400a39d285f372e4": ("m17b",),
        "59f3ca898e0930f146b02f324d6812918a18e2bc1a76c888483a6873ef115d22": ("m17b",),
        "8b3bca33db0411ba4667982e529be2fac6e8e9c4dbe8faa654abeebc953df4e2": (
            "m17b_open",
        ),
        "7a86672ca6db38ed71c4479deb7dd541e06bca4ef076be9b7e07ec38b71b2e37": (
            "m17b_open",
        ),
        "89e545802015da84ceaf1e0e499b4b16cacc0a3205ccae23beb889675afd434c": legacy_local,
        "940d6039b1fd71f84a7a33ee2e6d058f2b4aa208735f83c414e717cef93d2e90": legacy_local,
        "48d5e5171be9acfdce427cd8be5dd64140356050574e955da38d02750c52d2c7": legacy_support,
        "49c438a6ac1c59eb688b6fcbd46af44e3aff57ced787761b95968984f36fb847": legacy_support,
        "c530ed9448bad4a139e2b0183aab3e4a9f318869a2058d421e9fd7ecd41deea0": legacy_base,
        "1734f3055d41793a417a4df41a0beba45771fd972bb2ba47229b9d2ac6b838db": legacy_base,
    }
    # Complete pre-M19 source bundles, including each tracked line-ending variant.
    before_opening = {
        "ef055eded42a782a2ce6c347b2b024c348c2dfff78d9ca28590ed54c87fd11af": legacy_base,
        "683ff973af8ac91c815a092927023ee1501afb702ac40a36c1d6bdfa1eed2438": legacy_base,
        "4097e168f3901679750213f96ecdffed2cfa96ce2ecd2bc6871ac5cdd5124540": (
            "m17b_open",
        ),
        "574381cf4b7fc301c6cb3a69901a5b05a47748849f2911939e0a8c51d18263a9": (
            "m17b_open",
        ),
        "3a6af25a3ddf00900250c17bc3827ec182c0d959301b29d9df0df6fff93928bc": (
            "m18_open",
        ),
        "5316871a840d69ff6fb719e6476d9d6d4df45ae73d4e0130ab3189a64a0d1d7f": (
            "m18_open",
        ),
        "0f1eddbddaddeac764191a39b69a0d5733a741186b1e7187a86afec1da39b361": legacy_support,
        "d33b88c721882600c0d7d361651c38908ca9e83246839f7aabbdceec8163d5ea": legacy_support,
        "d5ac6705b9a7426da62c78a08063f1b5012bde0b858f6125a0662c7cbff3a8c8": legacy_local,
        "df5075c227cc261653db4c49e1341599d2cf83aa6212b294a4d34ebbaa9cc3e5": legacy_local,
        "ed081cec2d9cfc1bc7b75bbf005b3a3c048eb6b42359bed8841ef252341993a0": ("m17b",),
        "11047ff10a0db05b56929fa6c54af96124cc5a58299bf2022535cf5bbb06aac1": ("m17b",),
        "268bc925ef873403b99851b6e5bfa17390e7d44caf5b41b8f3c7c74d1a25fb2f": ("m18",),
        "59feb23a088f72892b2949d358aa1be8ec2f211e71f654c10e1a97465d991dc8": ("m18",),
    }
    # Whole source bundles from 4dae9d7 before introducing the M20 selector.
    before_brake = {
        "7a487f2e741a93f1cc888c8b5c62e349b31d1b2de3be030b1da422e6d79ff1fd": legacy_base,
        "50587443041500e3d417134663caf0c45f5207ed83fb19ad0d99defc6e4de83d": legacy_base,
        "41317209b59332c602f3ae976ffed446ca5ca3dd606baee6f2e8bb740c3d8453": (
            "m17b_open",
        ),
        "0c576a55f87428d575c66a6c4c02062fc9c25e05b7c996af2864bc341ec76791": (
            "m17b_open",
        ),
        "4848d7fc5afa386a0a4aee7227052db4decb6e2dd4e18d500f80bc2564d6e3b5": (
            "m18_open",
        ),
        "070eccade7613a1272bc7b137197937062a27acc8df96c18166c8bff7571345f": (
            "m18_open",
        ),
        "80c77cf2dea5e81f41d067afb2dbe2cad0ef3917a1a1ca38eb0f49c2aacbf8d5": legacy_support,
        "6292a3ebf321f51c48eafbfb0073c2cd0b16c1c1619a79d6633cf03a62bd730b": legacy_support,
        "624d13bc311aedf29f02b7c81b81b0cd5764232f3ff6b9cbff8b3c934e70b79c": legacy_local,
        "d571dfe1c56404a4a7cd688ecef4aed371d05e505d2528449807b620decad1ae": legacy_local,
        "03acd26c4770065b7e3584c29ad02067ed4f0cd48a950c4b1b0c67466ece7e79": ("m17b",),
        "a04df5d8bad3fd9556136d0cdf1b13b63c8315f78ecf5a10448221b7b1b41fe9": ("m17b",),
        "dcbd186188875494e764d6362b4196dc21a2b29cbcc7bce9cdbe3c214b2ffab8": ("m18",),
        "73c3df02d296d2ed9f96cc09d29e6b3e2fd5207a95a85c1f40ee9e720fa0dfe8": ("m18",),
        "526fbe4c99d58ae6c0fbebdb3d27f559ef5ad4c5e6a37d206108825916c512e8": ("m19",),
        "6b05839de802d22228c4a9a20b6b3da7d820be2982f95e9c6df2f4d51fdec65a": ("m19",),
    }
    # Whole source bundles from 214280a before distinct execution references.
    before_relief = {
        "10134e73cc9e2cbd32445981bdaa8cbffe0d778abfee22a6a2c220b3aa93b891": legacy_base,
        "d9def1a90c0fb6598c175c2cfb55c4000270227177d7c2cf5b8c051b52224ef9": legacy_base,
        "8ebf0dee8cbbc42f36c879a93735c577fbe425499d3040f5a2a30dacc2c70a48": (
            "m17b_open",
        ),
        "a1438af2a209326e7ac12f736f7e4ac0cd10613a598bb254d9b2a8e9bc21e3b2": (
            "m17b_open",
        ),
        "b0f8ae553840efd5cb8af2151a2ec5a0bf6312aaf83d5a325e68fe9478853059": (
            "m18_open",
        ),
        "d89b06512b549c803f8b7e27111bafbf6b62abbdbd8205588589aca65d448772": (
            "m18_open",
        ),
        "3e05db1797401470797698a13f49a6e2b50c6b4310ea375cea6247a8bb8194fb": legacy_support,
        "267d42389bf9bf52bf741a960bf27816fd6db4b71dd1bac299ef68d9a157855c": legacy_support,
        "90ddba62bd68791eaa28cdc220221166e063c33b6e68af9d8c1577b51be4314e": legacy_local,
        "cdf16b44cd6c3d556a74111c6d36a02a8f5e4b07131b21023d3b5569a2489806": legacy_local,
        "c5b72e258819300d377f5ac05f575f2d0e8019a89a8088f859fed81dcbd51f0a": ("m17b",),
        "bac184b425f3c0935e339db506f53e13eb9eaec4c36e6609448b874a40333e18": ("m17b",),
        "43fe306f838d4a29297e04552ccbbe006e620d5debdcee74534717103042d49e": ("m18",),
        "928bb30ae051f8ac7f1d0db37806b0b226d22e2045969f3f943402ba87897775": ("m18",),
        "22018ce92fa963a9057c0c2efd68a4f9d2f52933d5d461a5a78af61a7c36d3fe": ("m19",),
        "09387196c6fc5e1b0dc71fe8c4c05642fa0c0353c8b6728a4b115895ab028266": ("m19",),
        "d83b7e579eb85147e6dbc77a763db9b7944985ca5eb31f0fdde2be154dec879c": ("m20",),
        "b36340319e63dd240795bdf19f11bc00ae1f0fe44e4dd9638529304a84f50b2c": ("m20",),
    }
    # Frozen M23 comparison before the M24 trim and stratified suite.
    before_posture = {
        "66bcb1e792d2a3b3b2f107cf9b337bf472989a38b1d7230cb27645ab0b367a4e": legacy_base,
        "046e94707fb9a0a29cef13fb4d2a0a95f863893b356d3fe7edaf74d6b09a94d9": (
            "m17b_open",
        ),
        "debbf560b5e0db434cd4c31656642cb9a5c0d1993505a9873ac5521aefb54fd0": (
            "m18_open",
        ),
        "6d55e1e59b43e2622372d3baa47673cb89332dddbcb86614ac06e99c75486231": legacy_support,
        "c3c3f0cd6bc9b9863166f4427a0412d14ca0afc960e371ce396c46296dc783e5": legacy_local,
        "d8217e2bcd29e3ce0746690981e18913f27300e932f710da4111034f909a42a8": ("m17b",),
        "6bd9674ca7e237cfeaa7e2b50e2e315f903a842c59bb8aef2fea38a0b4bacf5b": ("m18",),
        "83ddf1d977fd405caa468faad2b98a409de3b8cb4370bdb152d2350735c90fe7": ("m19",),
        "4eb01dde39a6280c826ebfe98983654a1a5da4ab9f951e65b3b7eff15932d893": ("m20",),
        "2b53870f35b37843a846347403e527f89f5c3438a3b829211febaf79509d3780": ("m20f",),
        "971c15af0b7a4532e9750f96ca42f834abe3516ec319cbb8f5a788dc6392c41c": (
            "m21",
            "m22",
        ),
        "fb3acf521b0fa0d707b21b83a85ce37e7d82eacd53cb815f2bec1632f7567a2c": (
            "m21f",
            "m22f",
        ),
        "fe00bd0d0d9fb1dd5a683b26aad21d801ac2b0c2089e52e2114dd32165683e07": ("m23",),
    }
    # Bundles frozen at 2ac57b4 before the late-only M23 extension.
    before_extension = {
        "77ce72217fe513347ea9bb2020a06274a750803293372d5ee2729d7c7c14833e": legacy_base,
        "88edb7237039dd022b3b85bc8accfaf3f1fced64c5cd99bd8db4d1e602a3611b": (
            "m17b_open",
        ),
        "9c6046e8e8bbf58903887668264f21fd6dcd1332cf3c431f50a71ffbe2bd5a5a": (
            "m18_open",
        ),
        "8e2818eaef420404751dffe2ddd074e58eaec908cff702ef1791774738525236": legacy_support,
        "f3d9515813454e4a41b363c2deb622e7d70f82657fa93a0db935104def6ead40": legacy_local,
        "da1bfc6a3b4e8f5fb44c0f391192403b362a5f698846677acded778feebc92d8": ("m17b",),
        "3c1bf9911c77961621a62ef9e8b6dfe6566ff3f014c765fb9e199615ad3e914b": ("m18",),
        "c984185fdfbaa2f098cccc2e03354c5ff56f32737817635e5d0fd1cec83a9893": ("m19",),
        "9e5cbcc1e7d815b421ea0932514b5b4e787d5110fcfb7004ddd799a849108e2d": ("m20",),
        "705f322c03d1e11bf931ab3b1ea6ebb3d52b1b6a2319a38c344c4d378518a5f7": ("m20f",),
        "3eb5d63890ed9df70335ec74f6f7aa33f5b4fbba1b714c8156f8b501ff4ea961": (
            "m21",
            "m22",
        ),
        "b8cf9db0c015ab0324fe69f829e465df3c58ae91f2921faf98e30d2556c59805": (
            "m21f",
            "m22f",
        ),
    }
    before_refit = {
        "e35764430ac8d75013c3b84b99333de216118b61424c340c6243e6ae24435a27": legacy_base,
        "20669168f7fb45d25c9a4a9939ec4a71b545d28d93ca2aa604f8ab4ead5f474f": legacy_base,
        "4287e312aafbddfa28dffece2f9085ff2f4d9cb142f267ca5650c48bd7b7c73e": (
            "m17b_open",
        ),
        "2545cb3992cfa839d902af06c927551f66ce3498957c5bf08504c496d81a9675": (
            "m17b_open",
        ),
        "e98d1da3ebda6afd50aacdc657a0fd10e5efa120dcf4759b3b7157ac31756a23": (
            "m18_open",
        ),
        "93395f1ec38e61c5074c0fc670c0eb8d42d30df67e89c7dbc752db378ce6b78d": (
            "m18_open",
        ),
        "2dee99552f3f0f033ac93e5fa6c94c397c585709ecea06ef6d2f9b9790fdb2c9": legacy_support,
        "2693f47a087a3f6ed109832a311cef36d579448e71b260279f054aae8211fa76": legacy_support,
        "45c943a870fb1c9667bddd69b28397becb9cacf17f4c6197d0cae0808000370b": legacy_local,
        "cc40e766fdc85cbda802ec56ce5b3753b0fd0afb80f04dc25d82923157451730": legacy_local,
        "e4cda9aff870b35e6d685c7b5fc7faf1a6ffdb79b6574de75b267a07fd0d1b20": ("m17b",),
        "d5e094c68365e30d8702921843a9464d0993dd946512caa5bf46f410f630f0ba": ("m17b",),
        "79bb7f79b2beb5497c83b1d2b8756064456f52402ed5081fcf90afd3c1bd26c9": ("m18",),
        "f895d3ed880f3e94a27a544bcd818b910ab7734b907f756623262bc0725b0135": ("m18",),
        "a526a7978eafa2ec499d998eba9c4a6ed2d672cedbfb3f5314730a6e27f78002": ("m19",),
        "b5deb0a1c9c4abccf7c4c7386796bfa5f2881cd0c5fc9b91e1a8fb8bede0263d": ("m19",),
        "674dbce2273fe0ee1ba905a6c8b57916097be4f1d023676f92b666b169f4c2b9": ("m20",),
        "c4ada8ff2d0e10026da89cd00f5c8a46db621e053bd6862d83f5c0c507ea5a4a": ("m20",),
        "349a0f95e0444b771e6b9cb4a56aba0fe5f9cf472830762d60ec5ae365c4b78e": ("m20f",),
        "908b3d40aec870725691da9851eb917e0f10493db1e0da86da7c868604da828a": ("m20f",),
        "994f26ff561f1be4ac2ffeca669de7b294f0d5fe44fa39c2bb4953c9076bdc6e": ("m21",),
        "99fe59f2a6a01ee1a8136e1d2ba33383adc87b1ee94ba019ec06269ad18c13a9": ("m21",),
        "5784bb8b8af2c15c713e87887ee4b3dc78ef26dd294670e01e4455400002f313": ("m21f",),
        "ef79e7fea9c550e3ba2ad905a8dcb1f6d9038399f9f65b1d477440553e13897e": ("m21f",),
    }
    archived = (
        policy in before_posture.get(stamp, ())
        or policy in before_extension.get(stamp, ())
        or policy in before_refit.get(stamp, ())
        or policy in before_relief.get(stamp, ())
        or policy in before_brake.get(stamp, ())
        or policy in before_opening.get(stamp, ())
        or policy in before_active.get(stamp, ())
        or (not mixed and policy in previous.get(stamp, ()))
    )
    if (
        same_sources(expected["sources"], header["sources"])
        or stream_sources.pre_trim(policy, stamp, relay=False)
        or (archived and not set(tags).intersection(trial.stride_panel.SETS))
    ):
        expected["sources"] = header["sources"]
    require(
        protocol.pack(header) == protocol.pack(expected),
        "changed environment, source, or manifest",
    )
    return header, [
        describe(job, policy, row)
        for job, row in zip(
            trial.select(tags, groups, mixed_drive=mixed), raw, strict=True
        )
    ]


def statistics(rows):
    return dict(
        reader.statistics(rows),
        counts_by_length=dict(
            Counter(r["planned"] for r in rows if r["outcome"] != "failed")
        ),
        reactions=dict(Counter(x["trigger"] or "none" for x in rows)),
    )


def paired(before, rows):
    result = reader.pair(before, rows)
    counts = Counter(
        a["outcome"] + "->" + b["outcome"] for a, b in zip(before, rows, strict=True)
    )
    result.update(transitions=dict(counts))
    if all(
        r["family"] in stream.NEW_SEED or r["family"] in trial.stride_panel.SETS
        for r in rows
    ):
        cluster = defaultdict(list)
        for a, b in zip(before, rows, strict=True):
            cluster[(b["family"], b["cluster"])].append(
                int(b["outcome"] == "complete") - int(a["outcome"] == "complete")
            )
        if len(cluster) > 1 and len(set(map(len, cluster.values()))) == 1:
            mean = np.asarray([np.mean(x) for x in cluster.values()])
            rng = np.random.default_rng(163054)
            sample = mean[rng.integers(len(mean), size=(5000, len(mean)))].mean(axis=1)
            result.update(
                clusters=len(cluster), ci95=np.percentile(sample, [2.5, 97.5]).tolist()
            )
    return result


def report(folder, baseline=None):
    h, rows = verified(folder)

    def groups(data):
        result = reader.groups(data)
        if h.get("mixed_drive"):
            for row in data:
                key = f"torque_{row['drive']['torque_scale']:.2f}"
                result[key].append(row)
                result[f"{key}/{row['family']}"].append(row)
        return result

    table = {k: statistics(g) for k, g in groups(rows).items()}
    previous = None
    if baseline:
        old, prev = verified(baseline)
        previous = old["policy"]
        require(
            old["input_sha"] == h["input_sha"]
            and previous not in trial.OPEN
            and h["policy"] not in trial.OPEN,
            "unmatched guard",
        )
        index = groups(prev)
        for k, g in groups(rows).items():
            table[k]["paired"] = paired(index[k], g)
    return dict(
        policy=h["policy"],
        previous=previous,
        counts=table,
        groups=h["groups"],
        source="rechecked_offline_stream",
        input_sha=h["input_sha"],
        hardware_output=False,
        authorizes_motion=False,
        failures=[r for r in rows if r["outcome"] == "failed"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--pair", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = report(a.path, a.pair)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            f.write(protocol.pack(result) + "\n")
    for k, stats in result["counts"].items():
        if "/" not in k:
            print(
                k,
                *[f"{j}={stats[j]}" for j in ("total", *reader.OUTCOMES)],
                stats["errors"],
            )


if __name__ == "__main__":
    main()
