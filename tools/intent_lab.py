"""Render a local-only Chinese replay of synthetic TaskController decisions."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))
try:
    from task_control import TaskController
finally:
    del sys.path[0]

COMMANDS = {
    "看向人": ("frame_person", "person:demo"),
    "检查七号": ("inspect_tag", "tag:7"),
    "检查十二号": ("inspect_tag", "tag:12"),
    "接近七号": ("approach_tag", "tag:7"),
}
NORMAL = "正常"
STOP = "停止"
CASES = (NORMAL, "遮挡再出现", "旧帧", "画面冻结", "缺测距", "标签换号")
ACTIONS = {
    "hold": "等待",
    "head_yaw": "构图建议",
    "capture": "标记一帧",
    "stop": "已锁定",
}
TEXT = {
    "acquiring_three_frames": "正在确认目标。先等三张不同的新帧。",
    "center_target": "目标偏离中线。只显示构图建议，不驱动头部。",
    "target_centered": "目标在中央，保持观察。",
    "save_this_frame": "已稳定居中，模拟标记这一帧。没有拍照或保存图像。",
    "forward_not_enabled": "目标有距离数据。此演练禁用迈步，只能等待。",
    "metric_range_or_error_missing": "缺少距离或误差范围，停止接近任务。",
    "target_missing_or_changed": "目标消失或编号不符，停止本轮。",
    "camera_stale": "观测超过 250 毫秒没有更新，停止本轮。",
    "await_new_image": "仍是同一张观测，等待更新。",
    "operator": "收到停止指令，已结束本轮。",
    "not_allowed": "只接受四个按钮的原词和“停止”。请重置后再试。",
}


def supported(command):
    if command not in COMMANDS:
        return ()
    mode, target = COMMANDS[command]
    return tuple(
        name
        for name in CASES
        if (name != "缺测距" or mode == "approach_tag")
        and (name != "标签换号" or target.startswith("tag:"))
    )


def observation(target, case, i):
    """One fixed 50 ms synthetic sample. No image or real sensor."""
    t = 1000 + 50 * i
    stamp, visible = t, target
    measured, event = True, "目标可见"
    if case == "遮挡再出现":
        if 4 <= i <= 6:
            visible, event = None, "目标被遮挡"
        elif i >= 7:
            event = "目标已重现"
    elif case == "旧帧" and i == 4:
        stamp, event = t - 350, "送入旧帧"
    elif case == "画面冻结" and 4 <= i <= 10:
        stamp, event = 1150, "时间戳冻结"
    elif case == "缺测距":
        measured, event = False, "测距缺失"
    elif case == "标签换号" and 4 <= i <= 6:
        visible = "tag:12" if target == "tag:7" else "tag:7"
        event = "编号改变"
    if (case == "旧帧" and i > 4) or (case == "画面冻结" and i > 10):
        event = "画面已更新"
    if case == "标签换号" and i > 6:
        event = "原编号恢复"
    x = (0.60, 0.50, 0.36, 0.18)[min(i, 3)] if i < 4 or event == "时间戳冻结" else 0.0
    obs = dict(
        t=stamp / 1000,
        imu_t=t / 1000,
        tilt_deg=0.5,
        head_yaw_deg=0.0,
        gait_state="idle",
        support="double",
        target_id=visible,
        confidence=0.95 if visible else 0.0,
        x=x,
    )
    if visible and measured:
        obs.update(range_m=0.86, range_error_m=0.02)
    return (
        t / 1000,
        obs,
        dict(
            ms=i * 50,
            age=t - stamp,
            event=event,
            x=x,
            seen={"tag:7": "07", "tag:12": "12", "person:demo": "人", None: ""}[
                visible
            ],
            range=obs.get("range_m"),
        ),
    )


def frame(intent, ctrl, meta):
    # Export labels and synthetic observations only. Discard all numeric head requests.
    if (
        intent.get("intent_only") is not True
        or intent.get("action") not in ACTIONS
        or intent.get("reason") not in TEXT
        or ctrl.allow_bursts
        or ctrl.ticket is not None
        or ctrl.count != 0
        or "ticket" in intent
    ):
        raise ValueError("任务输出超出演练许可范围，未生成页面。")
    return dict(
        meta, action=intent["action"], reason=intent["reason"], marked=ctrl.captured
    )


def play(command, case=NORMAL):
    """Compile one complete run. Once stopped, a later frame cannot restart it."""
    ctrl = TaskController(allow_bursts=False)
    command = command.strip(" \t") if isinstance(command, str) else ""
    if case not in supported(command):
        result = ctrl.stop("operator" if command == STOP else "not_allowed")
        return [
            frame(
                result,
                ctrl,
                dict(ms=0, age=None, event="无观测", x=0, seen="", range=None),
            )
        ]
    ctrl.start(*COMMANDS[command])
    rows = []
    for i in range(14):
        now, obs, meta = observation(COMMANDS[command][1], case, i)
        row = frame(ctrl.tick(now, obs), ctrl, meta)
        if rows and rows[-1]["action"] == "stop" and row["action"] != "stop":
            raise ValueError("停止后意外恢复，未生成页面。")
        rows.append(row)
    return rows


def catalog():
    clips = {c: {k: play(c, k) for k in supported(c)} for c in COMMANDS}
    return dict(
        clips=clips,
        cases=CASES,
        accepted=STOP,
        manual=play(STOP),
        rejected=play(""),
        actions=ACTIONS,
        text=TEXT,
    )


def render():
    payload = json.dumps(catalog(), ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return PAGE.replace("__PAYLOAD__", payload)


def main(argv=None):
    p = argparse.ArgumentParser(description="离线生成文字指令演练网页。只含合成观测。")
    p.add_argument("--out", required=True, type=Path, help="新目录，例如 runs/intent01")
    out = p.parse_args(argv).out
    try:
        html = render()
        out.mkdir(parents=True, exist_ok=False)
        with (out / "index.html").open("x", encoding="utf-8") as f:
            f.write(html)
    except FileExistsError:
        print("STOP  目录已存在，请用新名称保留原件。")
        return 2
    except (OSError, ValueError) as exc:
        print("STOP  未完成，请检查输出路径和项目版本。", exc)
        return 2
    print("已生成", out / "index.html")
    print("双击打开即可。仅回放文字和合成观测，不连接机器人，不可充当急停。")
    return 0


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<title>Microduck · 文字指令演练台</title>
<style>
:root{--ink:#17322e;--wash:#f2f4ed;--a:#0b7058;--mint:#d8f1e6;--y:#ffcb57;--red:#ad3239;--line:#dce3d9}
*{box-sizing:border-box}body{margin:0;background:var(--wash);color:var(--ink);font:15px/1.55 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:1050px;padding:22px 22px 32px;margin:auto}header,.row,.switches,.sel,.dock,.banner{display:flex;align-items:center;gap:9px}
header,.between,.dock,.banner{justify-content:space-between}.brand{font-size:17px;font-weight:800;letter-spacing:.5px}
.small,small,.cap{font-size:13px;color:#546960}.cap{letter-spacing:1.2px;font-weight:700}
.pill{display:inline-flex;align-items:center;gap:6px;border-radius:25px;padding:4px 11px;background:var(--mint);font-weight:700;color:#125c48;font-size:13px}
h1,h2,p{margin:0}h1{font-size:clamp(26px,4vw,38px);line-height:1.2;letter-spacing:-1px}
h2{font-size:16px}.intro{margin:26px 0 20px}.intro p{margin-top:8px;color:#435b53}
.grid{display:grid;grid-template-columns:4fr 5fr;gap:16px;align-items:stretch}
.box,.dock{background:white;border:1px solid var(--line);border-radius:20px;padding:22px}
.box{min-width:0}button,textarea{font:inherit;color:inherit}button{font-weight:700;border-radius:11px;min-height:44px;line-height:1.3;background:#f3f6f1;border:1px solid #e2e8de;cursor:pointer;padding:8px 12px;white-space:nowrap;touch-action:manipulation}
button:disabled{opacity:.54;cursor:default}button:disabled[aria-pressed=true]{opacity:.8}button:focus-visible,textarea:focus-visible{outline:3px solid #c17403;outline-offset:2px}
button:not(:disabled):hover{filter:brightness(.95)}button[aria-pressed=true]{color:#fff;background:var(--a);border-color:var(--a)}
.sel{display:grid;grid-template-columns:1fr 1fr;margin:12px 0}
textarea{display:block;border:1px solid #a1b3a6;background:white;width:100%;border-radius:11px;resize:none;height:47px;line-height:25px;padding:10px}
.field{margin:20px 0 10px}.hint{font-size:13px;color:#56685f;margin-top:5px}.switches{display:grid;grid-template-columns:repeat(3,1fr);gap:7px}
.switches button{font-size:14px;padding:7px 3px}
.n{display:inline-flex;justify-content:center;align-items:center;width:23px;height:23px;border-radius:7px;margin-right:6px;background:var(--mint);color:#0a6a53;font-size:14px}
#go{width:100%;background:var(--y);border-color:#edba4a;font-size:17px;margin-top:16px;color:#222e26}
.screen{scroll-margin-block-end:80px;background:#132e2b;border-color:#183432;color:white;display:flex;flex-direction:column;gap:12px}
.screen .cap,.screen small{color:#bed7cb}#status{background:#d8f1e6;color:#125c48}
.locked #status{background:#ffdfd8;color:#8a161f}.locked #decision{color:#ffbcb6}
.scene{height:155px;position:relative;display:grid;place-items:center;overflow:hidden;border-radius:13px;background-color:#1d3f3a;background-image:linear-gradient(#96baa812 1px,transparent 1px),linear-gradient(90deg,#96baa812 1px,transparent 1px);background-size:24px 24px}
.scene:before,.scene:after{content:"";position:absolute;background:#a1c6b741}.scene:before{height:100%;width:1px}.scene:after{width:100%;height:1px}
#dot{display:grid;place-items:center;color:#182d25;background:var(--y);font:bold 26px/1 system-ui,sans-serif;position:absolute;left:50%;transform:translateX(-50%);width:58px;height:58px;border-radius:15px;z-index:1;box-shadow:0 0 0 5px #132e2b,0 0 0 6px #f9d489}
#dot[hidden],#empty[hidden]{display:none}#empty{z-index:1;background:#1d3f3a;color:#d1e4d9;padding:6px 10px}
#mark{position:absolute;left:10px;bottom:7px;color:#ffda84;font-size:13px;z-index:2}.stat{display:flex;justify-content:space-between;gap:6px;font-size:14px}
#track{display:grid;grid-template-columns:repeat(14,1fr);gap:4px}#track i{background:#41615a;height:7px;border-radius:6px}
#track .hold{background:#90d9be}#track .head_yaw{background:#80b5fd}#track .capture{background:#ffd06a}#track .stop{background:#f98c80}
#decision{font-size:24px;font-weight:750;color:#93e6c9}#why{font-size:15px;color:#eff7f2;min-height:47px}
#reason{font:12px/1.5 ui-monospace,monospace;color:#bcd0c8;overflow-wrap:anywhere}
.dock{margin-top:14px;padding:13px 16px;border-radius:16px;position:sticky;bottom:6px;z-index:4;box-shadow:0 5px 18px #17322e0d}
#stop{background:var(--red);border-color:var(--red);color:white;min-width:96px}#toggle{background:var(--ink);color:#fff;border-color:var(--ink)}
#reset{background:white}.dock small{margin-left:auto}
footer{padding:18px 4px 0;line-height:1.7}footer p{margin-bottom:5px}
@media(max-width:750px){
main{padding:12px 12px 18px}.brand{font-size:15px}header svg{width:36px;height:33px}
.intro{margin:10px 0}.intro p{font-size:13px;margin-top:5px}.grid{display:flex;flex-direction:column;gap:10px}
.box{padding:13px;border-radius:16px}.sel{grid-template-columns:repeat(4,1fr);margin:8px 0;gap:5px}
button,.switches button{font-size:14px;padding:6px 5px}.sel button{font-size:13px}.hint{font-size:12px;margin-top:4px}
.field{margin:10px 0 7px}.switches{gap:5px}.screen{gap:8px}.scene{height:113px}
#go{margin-top:9px;min-height:44px}textarea{height:44px;padding:8px;font-size:16px}
.dock{margin-top:9px;padding:8px;gap:5px;bottom:4px;display:grid;grid-template-columns:repeat(4,1fr)}
.dock small{display:none}#stop{min-width:0}#decision{font-size:20px}#why{font-size:14px;min-height:42px}
#status,.pill,.stat,.cap{font-size:12px}.stat{flex-wrap:wrap}#dot{width:46px;height:46px;font-size:20px}
}
@media(max-width:360px){.sel{grid-template-columns:repeat(2,1fr)}.switches button,button{font-size:12px}.pill{padding:4px 7px}}
</style>
</head>
<body>
<main>
<header>
<div class="row brand"><svg width="46" height="40" viewBox="0 0 50 42" aria-hidden="true"><rect x="1" y="2" width="38" height="36" rx="14" fill="#0b7058"/><rect x="9" y="10" width="22" height="14" rx="7" fill="white"/><circle cx="23" cy="17" r="4" fill="#17322e"/><path fill="#ffc447" d="M27 22H40Q49 22 49 30H28Q24 29 27 22Z"/><path d="M10 29H16" stroke="#bce7d8" stroke-width="3" stroke-linecap="round"/></svg>Microduck<span class="cap">LAB</span></div>
<span class="pill">离线 · 合成观测</span>
</header>
<div class="intro"><h1>文字指令演练台</h1><p>选一条指令，观察目标消失后会怎样。只回放软件判断，不识别语音，不连接机器人。</p></div>
<div class="grid">
<section class="box">
<h2><span class="n">1</span>选指令，或在框内输入</h2>
<div id="choices" class="sel"></div>
<textarea rows="1" spellcheck="false" autocomplete="off" id="cmd" aria-label="输入指令" placeholder="输入如 看向人"></textarea>
<p class="hint">仅接受上面四句和“停止”。含糊或混合指令会锁定演练。</p>
<h2 class="field"><span class="n">2</span>选一种情况</h2>
<div id="cases" class="switches"></div>
<p class="hint" id="guide">灰色选项与本条指令无关。</p>
<button id="go">开始回放</button>
</section>
<section class="box screen" id="screen" aria-label="合成画面与判断">
<div class="banner"><strong id="title">等待开始</strong><span class="pill" id="status" role="status">待机</span></div>
<div class="scene"><span id="empty">合成目标示意区</span><div id="dot" hidden></div><span id="mark"></span></div>
<div class="stat"><span id="event">尚未输入</span><span id="age">帧龄 —</span><span id="distance">距离 —</span></div>
<div id="track" aria-hidden="true"></div>
<div class="banner"><span class="cap" id="count">帧 0 / 14</span><small id="ms">虚拟时间 0 ms</small></div>
<div><p id="decision">准备演练</p><p id="why">第一轮试“检查七号”。第二轮加上“遮挡再出现”，观察恢复画面时的判断。</p><p id="reason">TaskController · 禁用迈步</p></div>
</section>
</div>
<div class="dock"><button id="toggle" disabled>暂停</button><button id="next" disabled>下一帧</button><button id="reset">重置演练</button><small>仅控制本页回放，无法急停实机</small><button id="stop">停止</button></div>
<footer class="small"><p><b>锁定后怎么办？</b> 看完剩余帧。即使目标恢复，也要按“重置演练”，重新输入指令。此页停止键只能停止回放，无法急停实机。</p>
<p>合成观测间隔 50 ms，页面慢放约 9 倍。目标、遮挡与位置均为预设。程序没有麦克风、相机、串口和网络接口。</p></footer>
<noscript>请用支持 JavaScript 的本地浏览器打开 index.html。此页面无需联网。</noscript>
</main>
<script>
"use strict";
const D=__PAYLOAD__;
const $=id=>document.getElementById(id);
const put=(id,text)=>{$(id).textContent=text};
const keys=Object.keys(D.clips);
let selected=D.cases[0], rows=[], index=-1, timer=null, locked=false, faultAt=-1;
const clean=()=>$("cmd").value.replace(/^[ \t]+|[ \t]+$/g,"");
function button(id,label,fn){
 const b=document.createElement("button");b.type="button";b.textContent=label;
 b.addEventListener("click",fn);$(id).appendChild(b);
}
for(const key of keys)button("choices",key,()=>{$("cmd").value=key;controls()});
for(const key of D.cases)button("cases",key,()=>{selected=key;controls()});
for(let i=0;i<14;i++)$("track").appendChild(document.createElement("i"));
function controls(){
 const key=clean(),available=keys.includes(key)?Object.keys(D.clips[key]):[];
 if(!available.includes(selected))selected=D.cases[0];
 for(const b of $("choices").children){
  b.disabled=locked;b.setAttribute("aria-pressed",b.textContent===key);
 }
 for(const b of $("cases").children){
  b.disabled=locked||!available.includes(b.textContent);
  b.setAttribute("aria-pressed",available.length>0&&b.textContent===selected);
 }
 $("cmd").disabled=locked;$("go").disabled=locked;
 const more=index+1<rows.length;
 $("toggle").disabled=!more;$("next").disabled=!more;
 put("toggle",timer!==null?"暂停":"继续");
 put("status",locked?"已锁定":index<0?"待机":!more?"已结束":timer===null?"已暂停":"回放中");
 $("screen").classList.toggle("locked",locked);
 put("guide",locked?"先按“重置演练”。本轮不会自动恢复。":
    "灰色选项与本条指令无关。缺测距仅供接近任务。");
}
function halt(){if(timer!==null)clearInterval(timer);timer=null}
function draw(){
 const r=rows[index];
 if(r.action==="stop"){locked=true;if(faultAt<0)faultAt=index}
 const visible=Boolean(r.seen);
 $("dot").hidden=!visible;$("empty").hidden=visible;
 put("empty",rows.length===1?"已停止":"目标不可见");
 put("dot",r.seen);$("dot").style.left=(50+36*r.x)+"%";
 put("mark",r.marked?"已模拟标记一帧":"");
 put("event",r.event);put("age",r.age===null?"帧龄 —":"帧龄 "+r.age+" ms");
 put("distance",r.range===null?"距离 —":"距离 "+r.range.toFixed(2)+" m");
 put("ms","虚拟时间 "+r.ms+" ms");put("count","帧 "+(index+1)+" / "+rows.length);
 put("decision",D.actions[r.action]);put("reason",r.reason);
 const restored=["目标已重现","画面已更新","原编号恢复"].includes(r.event);
 put("why",locked&&index>faultAt&&restored?"画面已恢复。第 "+(faultAt+1)+" 帧的停止仍有效，不能自动继续。":D.text[r.reason]);
 for(const [i,bar] of Array.from($("track").children).entries()){
  bar.hidden=i>=rows.length;bar.className=i<=index?rows[i].action:"";
 }
 controls();
}
function advance(){
 if(index+1>=rows.length){halt();controls();return}
 index++;if(index+1===rows.length)halt();draw();
}
function start(title,clip){
 halt();rows=clip;index=-1;faultAt=-1;put("title",title);
 if(rows.length>1)timer=setInterval(advance,450);
 advance();
 if($("screen").getBoundingClientRect().bottom>document.querySelector(".dock").getBoundingClientRect().top){
  $("screen").scrollIntoView({block:"center"});
 }
}
function stop(){start("停止",D.manual)}
function run(){
 if(locked)return;
 const key=clean();
 if(key===D.accepted){stop();return}
 if(!keys.includes(key)||!Object.keys(D.clips[key]).includes(selected)){
  start("已拒绝",D.rejected);return
 }
 start(key+" · "+selected,D.clips[key][selected]);
}
$("cmd").oninput=controls;
$("cmd").onkeydown=e=>{
 if(e.key==="Enter"&&!e.isComposing&&e.keyCode!==229){
  e.preventDefault();run();
 }
};
$("go").onclick=run;$("stop").onclick=stop;
$("toggle").onclick=()=>{if(timer===null)timer=setInterval(advance,450);else halt();controls()};
$("next").onclick=()=>{halt();advance()};
$("reset").onclick=()=>{
 halt();locked=false;faultAt=-1;rows=[];index=-1;selected=D.cases[0];$("cmd").value="";
 $("dot").hidden=true;$("empty").hidden=false;
 for(const b of $("track").children){b.hidden=false;b.className=""}
 put("empty","尚无观测");put("title","等待新指令");put("mark","");put("event","尚未输入");put("age","帧龄 —");
 put("distance","距离 —");put("count","帧 0 / 14");put("ms","虚拟时间 0 ms");
 put("decision","已重置");put("why","请重新选指令和情况，再按“开始回放”。");put("reason","TaskController · 禁用迈步");controls();window.scrollTo(0,0);
};
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&!e.isComposing)stop()});
document.addEventListener("visibilitychange",()=>{if(document.hidden){halt();controls()}});
$("cmd").value=keys[1];controls();
</script></body></html>"""

if __name__ == "__main__":
    sys.exit(main())
