"""Silent captioned walkthrough video of SenseNet (1280x720, 24 fps) -> web/walkthrough.mp4.
Uses the real pipeline output in web/data.json and web/results.json."""
import json, math, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 24
WEB = sys.argv[1] if len(sys.argv) > 1 else "web"
D = json.load(open(f"{WEB}/data.json")); R = json.load(open(f"{WEB}/results.json"))
SC = {s["id"]: s for s in D["scenarios"]}
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"; FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
f = lambda p, s: ImageFont.truetype(p, s)
BG, PANEL, INK, MUTE, RED, AMB, BLUE, OK = (12,15,19), (22,27,33), (238,242,245), (154,166,177), (255,59,47), (243,168,59), (90,169,255), (111,125,137)
ease = lambda x: 0 if x <= 0 else 1 if x >= 1 else (4*x**3 if x < .5 else 1 - (-2*x + 2)**3/2)
cl = lambda x: max(0., min(1., x))

def mix(c, a, bg=BG): return tuple(int(bg[i] + (c[i] - bg[i])*a) for i in range(3))

def base(t):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    for k in range(14):                       # faint moving fiber strands
        y0 = 60 + k*48
        pts = [(x, y0 + 10*math.sin(x/140 + t*.6 + k)) for x in range(0, W + 20, 20)]
        d.line(pts, fill=mix(BLUE, .10), width=1)
        px = (t*120 + k*97) % (W + 200) - 100
        d.ellipse((px - 3, y0 + 10*math.sin(px/140 + t*.6 + k) - 3, px + 3, y0 + 10*math.sin(px/140 + t*.6 + k) + 3), fill=mix(BLUE, .35))
    return im, d

def caption(d, text, a):
    if not text: return
    fo = f(FR, 26); w = d.textlength(text, font=fo)
    d.rounded_rectangle((W/2 - w/2 - 20, H - 86, W/2 + w/2 + 20, H - 36), 10, fill=mix((0,0,0), .75*a))
    d.text((W/2 - w/2, H - 76), text, font=fo, fill=mix(INK, a))

def title(d, text, a, y=60, size=44):
    d.text((70, y), text, font=f(FB, size), fill=mix(INK, a))

def tree(d, a, t, fault=None, prog=1.0, alarms=0):
    cx, yO, yS, yB, yH = 640, 150, 230, 340, 470
    n, nb = 32, 4
    ox = lambda j: 120 + (j + .5)*(1040/n)
    bx = lambda b: (ox(b*8) + ox(b*8 + 7))/2
    red = lambda seg: fault is not None and (fault == "feeder" or seg == fault)
    d.rounded_rectangle((cx - 40, yO - 18, cx + 40, yO + 14), 6, fill=mix(INK, a)); d.text((cx - 18, yO - 13), "OLT", font=f(FB, 18), fill=BG)
    d.line((cx, yO + 14, cx, yS), fill=mix(RED if red("feeder") else OK, a), width=6 if red("feeder") else 3)
    for b in range(nb):
        rb = red(f"branch_{b}") or red("feeder")
        d.line((cx, yS, bx(b), yB), fill=mix(RED if rb else OK, a*cl(prog*2)), width=5 if rb else 2)
        for j in range(b*8, b*8 + 8):
            if cl(prog*2 - 1) <= 0: continue
            d.line((bx(b), yB, ox(j), yH - 12), fill=mix(RED if rb else OK, a*cl(prog*2 - 1)), width=2)
            on = rb and fault is not None
            d.rectangle((ox(j) - 9, yH - 12, ox(j) + 9, yH + 8), fill=mix(AMB if on else PANEL, a), outline=mix(INK, a*.6))
            if j < alarms: d.ellipse((ox(j) - 6, yH + 16, ox(j) + 6, yH + 28), fill=mix(RED, a))
        d.rectangle((bx(b) - 9, yB - 9, bx(b) + 9, yB + 9), fill=mix(PANEL, a), outline=mix(INK, a))
        d.text((bx(b) - 30, yB - 34), f"Branch {b}", font=f(FR, 16), fill=mix(MUTE, a))
    d.rectangle((cx - 12, yS - 12, cx + 12, yS + 12), fill=mix(PANEL, a), outline=mix(INK, a))

def scene_title(t, d, a):
    d.text((70, 250), "SenseNet", font=f(FB, 96), fill=mix(INK, a))
    d.ellipse((70, 222, 90, 242), fill=mix(RED, a))
    d.text((74, 370), "Fiber sensing from the power readings every home's ONT already sends", font=f(FR, 28), fill=mix(MUTE, a))
    d.text((74, 420), "Nokia Ideathon 2026 · focus area 2.5 Fiber Sensing", font=f(FR, 22), fill=mix(MUTE, a*.8))
    return "A walkthrough of the prototype, step by step."

def scene_problem(t, d, a):
    title(d, "The problem", a)
    stats = [(221717, "{:,}", "underground utility damages, US, 2025"), (51, "{}%", "of them hit telecom and cable networks"), (32, "{}", "separate alarms when one feeder is cut")]
    for i, (v, fm, lab) in enumerate(stats):
        k = ease(cl((t - .5 - i*1.2)/1.5)); x = 70 + i*400
        d.rounded_rectangle((x, 170, x + 370, 380), 14, fill=mix(PANEL, a*cl(k*3)))
        d.text((x + 24, 200), fm.format(int(v*k)), font=f(FB, 62), fill=mix(RED if i == 2 else INK, a*cl(k*3)))
        d.text((x + 24, 300), lab, font=f(FR, 18), fill=mix(MUTE, a*cl(k*3)))
    d.text((70, 420), "Sources: Common Ground Alliance DIRT 2025 summary. Faults are found late, and one break floods the NOC.", font=f(FR, 18), fill=mix(MUTE, a))
    return "Fiber gets damaged often, and today a single break becomes an alarm storm."

def scene_idea(t, d, a):
    title(d, "The idea: the splitter tree tells you where", a)
    fault = "branch_1" if t > 4 else None
    tree(d, a, t, fault, prog=ease(cl(t/3)))
    if t > 4: d.text((70, 560), "Loss on branch 1 lowers power only for the 8 homes below it.", font=f(FR, 22), fill=mix(AMB, a*cl(t - 4)))
    return "A loss on a fiber changes the power of every home downstream of it, and only those." if t < 6.5 else "So the pattern of homes that changed points to the faulty segment. No new hardware."

def scene_telemetry(t, d, a):
    s = SC["bend"]; title(d, "Real pipeline output: a 2 dB bend", a)
    x0, x1, y0, y1 = 110, 1200, 175, 560
    aff = list(range(8, 16)); others = [0, 1, 20, 28]
    vals = [v for i in aff + others for v in s["rx"][i] if v > -39]; lo, hi = min(vals) - .3, max(vals) + .3
    m = len(s["rx"][0]); upto = int(m*ease(cl(t/7)))
    for v in range(math.ceil(lo), int(hi) + 1):
        y = y1 - (v - lo)/(hi - lo)*(y1 - y0); d.line((x0, y, x1, y), fill=mix((43,51,60), a)); d.text((60, y - 9), f"{v}", font=f(FR, 15), fill=mix(MUTE, a))
    for i in others + aff:
        pts = [(x0 + k/(m - 1)*(x1 - x0), y1 - (s["rx"][i][k] - lo)/(hi - lo)*(y1 - y0)) for k in range(max(2, upto))]
        d.line(pts, fill=mix(RED if i in aff else OK, a*.9), width=2)
    d.text((x0, 570), "0 h", font=f(FR, 15), fill=mix(MUTE, a)); d.text((x1 - 30, 570), "24 h", font=f(FR, 15), fill=mix(MUTE, a))
    al = s["alerts"][0]
    if upto/m*24 > al["t_start_h"]:
        x = x0 + al["t_start_h"]/24*(x1 - x0); d.line((x, y0, x, y1), fill=mix(INK, a), width=2)
        d.rounded_rectangle((x + 12, y0, x + 470, y0 + 60), 8, fill=mix((60,20,18), a))
        d.text((x + 24, y0 + 16), f"{al['id']}: bend on branch 1, conf {al['confidence']:.2f}", font=f(FB, 19), fill=mix(INK, a))
    return "Classic 3 dB alarms stay silent. SenseNet flags the bend within 2 minutes."

def scene_storm(t, d, a):
    s = SC["feeder-cut"]; title(d, "Feeder cut: alarm storm vs one alert", a)
    k = int(32*ease(cl((t - .8)/4)))
    tree(d, a, t, "feeder" if t > .8 else None, alarms=k)
    d.rounded_rectangle((70, 540, 420, 640), 12, fill=mix(PANEL, a)); d.text((90, 552), f"{k}", font=f(FB, 50), fill=mix(RED, a)); d.text((190, 572), "classic alarms", font=f(FR, 20), fill=mix(MUTE, a))
    if t > 5:
        b = cl(t - 5); al = s["alerts"][0]
        d.rounded_rectangle((460, 540, 1210, 640), 12, fill=mix((60,20,18), a*b))
        d.text((480, 556), f"1 SenseNet alert · {al['label']} on the feeder", font=f(FB, 24), fill=mix(INK, a*b))
        d.text((480, 596), f"32 homes affected · confidence {al['confidence']:.2f} · run OTDR from the OLT port", font=f(FR, 18), fill=mix(MUTE, a*b))
    return "Every home loses signal at once. Today that's 32 tickets; SenseNet raises one alert." 

def scene_pipeline(t, d, a):
    title(d, "How it works", a)
    steps = [("1 Collect", "Rx power per ONT (OMCI / DDM) + PON tree"), ("2 Baseline", "Normal level per ONT, temperature removed"),
             ("3 Detect + localize", "CUSUM per ONT, deepest segment ≥ 80% anomalous"), ("4 Classify + alert", "Cut, bend, construction, water, tampering")]
    for i, (h, txt) in enumerate(steps):
        k = ease(cl((t - i*1.3)/1)); y = 160 + i*110
        d.rounded_rectangle((70 + (1 - k)*60, y, 1210, y + 90), 12, fill=mix(PANEL, a*k))
        d.text((100 + (1 - k)*60, y + 14), h, font=f(FB, 26), fill=mix(RED if i == 2 else INK, a*k))
        d.text((100 + (1 - k)*60, y + 52), txt, font=f(FR, 20), fill=mix(MUTE, a*k))
    return "Four steps, all in software. It could run inside an access controller."

def scene_results(t, d, a):
    title(d, "Results on simulated faults", a)
    d.text((70, 115), "1,500 simulated faults with known answers · not field data", font=f(FR, 20), fill=mix(AMB, a))
    rows = [("Faults detected", R["summary"]["detection_rate"], .52), ("Exact segment named", R["summary"]["segment_acc"], .174)]
    for i, (lab, sn, bl) in enumerate(rows):
        y = 190 + i*150; k = ease(cl((t - i*.8)/1.6))
        d.text((70, y), lab, font=f(FB, 24), fill=mix(INK, a))
        for j, (v, c, nm) in enumerate([(sn, BLUE, "SenseNet"), (bl, OK, "Per-ONT 3 dB")]):
            yy = y + 40 + j*40; d.rectangle((300, yy, 300 + 800*v*k, yy + 28), fill=mix(c, a))
            d.text((90, yy + 2), nm, font=f(FR, 18), fill=mix(MUTE, a)); d.text((310 + 800*v*k, yy + 2), f"{v*k*100:.1f}%", font=f(FB, 18), fill=mix(INK, a))
    d.text((70, 520), f"Alarms per fault: {R['compare'][2]['sn']} vs {R['compare'][2]['base']}   ·   False alerts per quiet day: {R['summary']['false_alerts_per_day']:.2f}", font=f(FR, 22), fill=mix(INK, a*cl(t - 2)))
    return "In simulation it finds nearly every fault and names the right segment far more often."

def scene_limits(t, d, a):
    title(d, "Limits and next step", a)
    ls = ["All data so far is simulated: real numbers will be lower.", "Segment-level location, not metre-level.", "Small, slow drift is the weak spot (40% found in the hard test).",
          "A screening layer, not a replacement for DAS.", "Next: test on the Fraunhofer HHI real-fault dataset, then a pilot port."]
    for i, l in enumerate(ls):
        k = cl((t - i*.6)/.6); d.text((90, 170 + i*62), "•  " + l, font=f(FR if i < 4 else FB, 24), fill=mix(AMB if i == 4 else INK, a*k))
    return "We state the limits openly. The next step is real data."

def scene_end(t, d, a):
    d.text((70, 270), "SenseNet", font=f(FB, 80), fill=mix(INK, a))
    d.text((74, 380), "Every home on the fiber is already a sensor.", font=f(FR, 30), fill=mix(MUTE, a))
    return ""

SCENES = [(scene_title, 5), (scene_problem, 8), (scene_idea, 10), (scene_telemetry, 10), (scene_storm, 10), (scene_pipeline, 8), (scene_results, 9), (scene_limits, 8), (scene_end, 4)]
total = sum(s for _, s in SCENES)
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "medium", "-movflags", "+faststart", "-an", f"{WEB}/walkthrough.mp4"], stdin=subprocess.PIPE)
tg = 0
for fn, dur in SCENES:
    for i in range(int(dur*FPS)):
        t = i/FPS; a = cl(t/.6)*cl((dur - t)/.6)
        im, d = base(tg); cap = fn(t, d, a); caption(d, cap, a)
        d.rectangle((0, H - 4, W*tg/total, H), fill=RED)
        p.stdin.write(im.tobytes()); tg += 1/FPS
p.stdin.close(); p.wait(); print("done", total, "s")
