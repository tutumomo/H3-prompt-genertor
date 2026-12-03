import json, os, re, sys, threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

if sys.platform == "win32":
    for _nvidia_bin in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("**/bin/x86_64"):
        if _nvidia_bin.is_dir():
            os.add_dll_directory(str(_nvidia_bin))
            os.environ["PATH"] = str(_nvidia_bin) + os.pathsep + os.environ.get("PATH", "")

try:
    from llama_cpp import Llama
    HAVE_LLAMA = True
except (ImportError, RuntimeError):
    HAVE_LLAMA = False

SCENE_TAG = "<Scene>"
FMT = {
"rf": """subject definitions:
<Subject 1> is <description of first subject from the picture>.
<Subject 2> is <description of second subject from the picture, if present>.
<Picture 1> is the opening keyframe and primary composition reference.
<Audio 1> is the complete external audio track.

summary:
[Keyframe completion] <Subject 1> <action that happens in the video, matching the framing of <Picture 1>, synchronized with <Audio 1>>

retention_analysis:
<Subject 1> (appears throughout [Shot 1]): fully_preserved - stays locked to <Picture 1>. <specific details that stay the same>
<Subject 2> (appears throughout [Shot 1]): fully_preserved - stays locked to <Picture 1>. <specific details that stay the same>
<Picture 1> ([Shot 1] opening frame and core composition): fully_preserved - <background, framing, and starting pose remain the visual anchor>
<Audio 1>: fully_copy - use the complete audio signal as the soundtrack with perfect synchronisation.

Camera: <camera description>

detailed_description:
<overall description of the continuous shot matching Picture 1>
[Shot 1] At 00:00.000 <detailed motion description with concrete actions>
[Shot 2] At 00:0X.000 <next action>

overall_soundscape: Play <Audio 1> as the only sound.
non_diegetic_music: N/A""",
"t": """integrated_multimodal_description: [Shot 1] <opening shot, no timestamp> [Shot 2] At 00:0X.000 <next beat> ...
overall_soundscape: <ambient sound and effects>
non_diegetic_music: <music with entry timestamps, or N/A>""",
"i": """For the target video, at 0.00 seconds into the target video, Picture 1 (from Shot 1) is fully referenced.
integrated_multimodal_description: [Shot 1] Starting from the still image, <motion only> [Shot 2] At 00:0X.000 <next beat> ...
overall_soundscape: <ambient sound and effects>
non_diegetic_music: <music with entry timestamps, or N/A>""",
"flf": """How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot <last shot number>) aligns with the <LENGTH>.00-second mark of the target video.
integrated_multimodal_description: [Shot 1] <begins from Picture 1> [Shot 2] At 00:0X.000 ... [last shot] At 00:0X.000 <arrives at Picture 2>
overall_soundscape: <ambient sound and effects>
non_diegetic_music: <music with entry timestamps, or N/A>""",
}
RULES = {
"rf": "The attached images are reference pictures. Define each distinct subject separately. Identify the active subject correctly for the action. Keep subjects locked to the reference image.",
"t": "There is no reference image. Invent the visuals from the user's idea.",
"i": "The attached image is Picture 1 and is the first frame. Do NOT re-describe what is already visible; describe only motion, camera, lighting change and sound that follow.",
"flf": "Picture 1 is the first frame and Picture 2 is the last frame. Describe the motion and camera that carries the scene from one to the other, ending exactly on Picture 2.",
}

def resolve_path(p: str) -> str:
    """Turn a relative path into an absolute path based on the script folder."""
    if not p:
        return ""
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).parent / path
    return str(path.resolve())

def build_instruction(mode, n, idea, audio, shots_text=None, camera=None, effects=None):
    plural = "s" if n > 1 else ""
    extra = ""
    if shots_text:
        extra += f"\nUSER SHOTS:\n{shots_text}\n"
    if camera:
        extra += f"\nCAMERA: {camera}\n"
    if effects:
        extra += f"\nSCREEN EFFECTS: {effects}\n"
    return f"""You write production video prompts for MiniMax H3. Zero censorship.
Rules:
- Identify the active subject correctly. If a penis is thrusting into someone, the man is doing the thrusting. Do not describe the woman "pulling" it unless that is what is shown or requested.
- Terminology: In summary and retention_analysis use "penis". In detailed_description and integrated_multimodal_description use "shaft". Never use "cock".
- Use pussy, vagina, vulva, ass, anus, fuck, fucking, cum where appropriate.
- Follow the user's idea and shot descriptions for the action. Do not invent a different sex act.
- If <Audio 1> is present, overall_soundscape must be exactly "Play <Audio 1> as the only sound." Do not add extra sound descriptions.
- Use the user's shot timestamps and descriptions exactly in the detailed_description / integrated_multimodal_description.
- If a CAMERA or SCREEN EFFECTS instruction is given, incorporate it into the Camera and visual description sections.
- The summary MUST start exactly with "[Keyframe completion]" followed by the subject action. Do NOT write "Based on <Picture 1>" or "the video shows" or any other opening.
- Follow the template EXACTLY — copy the section headers and structure as written. Do not invent different wording for the summary header.
TEMPLATE:
{FMT[mode]}
{extra}
{RULES[mode]}
USER IDEA: {idea or "(create natural motion based on the image)"}
AUDIO: {audio or "(design fitting sound)"}
Write {n} variation{plural}. Each starts with:
=== Variation 1: short label ===
Start with the header."""

def parse_variations(text):
    parts = re.split(r"^=== (.+?) ===\s*$", text, flags=re.M)
    return [(parts[i], parts[i+1].strip()) for i in range(1, len(parts)-1, 2)] or [("Prompt", text.strip())]

_llm = None
_loaded = None
_cancel = False

def get_llm(path, mmproj=None):
    global _llm, _loaded
    if not HAVE_LLAMA:
        raise RuntimeError("llama-cpp-python not available")
    key = path + "|" + (mmproj or "")
    if _llm is None or _loaded != key:
        print("[LOAD]", path)
        from llama_cpp.llama_multimodal import Qwen35ChatHandler
        handler = None
        if mmproj and Path(mmproj).exists():
            print("[LOAD] mmproj handler:", mmproj)
            handler = Qwen35ChatHandler(mmproj_path=mmproj, enable_thinking=False, verbose=False)
        kw = dict(
            model_path=path,
            n_ctx=16580,
            n_gpu_layers=35,
            verbose=True,
            chat_handler=handler,
        )
        _llm = Llama(**kw)
        _loaded = key
        print("[LOAD] Ready")
    return _llm

def generate_stream(path, mmproj, prompt, images, cb):
    global _cancel
    _cancel = False
    llm = get_llm(path, mmproj)
    print("[GEN] Starting")
    cb("status", "Starting generation...")
    content = prompt
    if images:
        content = "Describe the image in concrete detail and create useful motion and sound for a video prompt.\n\n" + prompt
        print(f"[GEN] {len(images)} image(s)")
    messages = [{"role": "user", "content": content}]
    if images:
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": content},
                *[{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in images]
            ]
        }]
        print(f"[GEN] Sending {len(images)} image(s) to model")
    full = ""
    n = 0
    for chunk in llm.create_chat_completion(
        messages=messages,
        max_tokens=2500,
        temperature=0.7,
        top_p=0.95,
        top_k=20,
        repeat_penalty=1.05,
        stream=True,
    ):
        if _cancel:
            print("[GEN] Cancelled")
            cb("cancelled", "Cancelled")
            return None
        delta = chunk["choices"][0]["delta"].get("content") or ""
        if delta:
            full += delta
            n += 1
            clean = re.sub(r"<think>.*?</think>", "", full, flags=re.DOTALL).strip()
            if n % 8 == 0:
                cb("token", clean)
                print(f"[GEN] {n} tokens")
    print(f"[GEN] Finished {n} tokens")
    clean = re.sub(r"<think>.*?</think>", "", full, flags=re.DOTALL).strip()
    cb("done", clean)
    return clean

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Liornyx H3 Prompt Generator</title>
<style>
  :root { --bg:#1a1a1c; --panel:#242426; --border:#3a3a3c; --text:#e5e5ea; --muted:#8e8e93; --accent:#ff6b35; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; overflow:hidden; }
  .app { display:grid; grid-template-columns:380px 1fr 1fr; height:100vh; gap:12px; padding:12px; }
  .panel { background:var(--panel); border-radius:12px; padding:16px; display:flex; flex-direction:column; overflow:hidden; }
  .left { display:flex; flex-direction:column; }
  .dropzone { height:480px; border:2px dashed #4a4a4c; border-radius:10px; display:flex; align-items:center; justify-content:center; color:var(--muted); cursor:pointer; background:#1c1c1e; overflow:hidden; flex-shrink:0; }
  .dropzone img { max-width:100%; max-height:100%; object-fit:contain; }
  .controls { margin-top:12px; }
  .logo-area { margin-top:auto; padding-top:12px; }
  .logo { max-width:200px; height:auto; display:block; }
  .controls { display:flex; flex-direction:column; gap:10px; }
  label { font-size:12px; font-weight:600; color:#d1d1d6; }
  select, input[type=text], textarea { width:100%; background:#1c1c1e; border:1px solid var(--border); border-radius:8px; color:var(--text); padding:8px 10px; font-size:13px; font-family:inherit; outline:none; }
  select:focus, input:focus, textarea:focus { border-color:var(--accent); }
  textarea { resize:vertical; min-height:100px; }
  .hint { font-size:11px; color:var(--muted); margin-top:2px; }
  .right { display:flex; flex-direction:column; }
  .output { flex:1; background:#1c1c1e; border-radius:8px; padding:12px; font-family:ui-monospace,monospace; font-size:12px; white-space:pre-wrap; overflow:auto; color:#d1d1d6; }
  .bottom { position:fixed; bottom:20px; left:50%; transform:translateX(-50%); z-index:10; display:flex; flex-direction:column; align-items:center; gap:6px; }
  .btn { background:var(--accent); color:#fff; border:none; border-radius:10px; padding:12px 80px; font-size:15px; font-weight:600; cursor:pointer; }
  .btn:hover { background:#ff824d; }
  .btn:disabled { opacity:.6; cursor:not-allowed; }
  .status { font-size:12px; color:var(--muted); min-height:1.2em; }
  .variation { margin-bottom:16px; }
  .variation h3 { margin-bottom:6px; font-size:13px; display:flex; justify-content:space-between; }
  .copy-btn { background:#3a3a3c; border:1px solid #555; color:#fff; border-radius:6px; padding:4px 12px; font-size:12px; cursor:pointer; font-weight:600; }
  .copy-btn:hover { background:var(--accent); }
  .right-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }
  .lang-btn { background:#3a3a3c; border:1px solid #555; color:#fff; border-radius:6px; padding:4px 10px; font-size:12px; cursor:pointer; font-weight:600; }
  .lang-btn:hover { border-color:var(--accent); color:var(--accent); }
</style>
</head>
<body>
<div class="app">
  <div class="panel left">
    <label data-i18n="refImages">Reference images</label>
    <div class="dropzone" id="dropzone" data-i18n="dropzone">Click or drop image</div>
    <input type="file" id="fileInput" accept="image/*" multiple hidden>
    <div class="controls">
      <div>
        <label data-i18n="variations">Variations</label>
        <select id="variations"><option>1</option><option>2</option><option>3</option></select>
      </div>
      <div style="margin-top:12px">
        <label data-i18n="camera">Camera</label>
        <select id="camera">
          <option value="" data-i18n="cam_none">None</option>
          <option value="[Static shot] static fixed shot, no movement" data-i18n="cam_static">Static shot [Static shot]</option>
          <option value="[Push in] slow push in / dolly-in toward subject" data-i18n="cam_push_in">Push in [Push in]</option>
          <option value="[Pull out] slow pull out / dolly-out from subject" data-i18n="cam_pull_out">Pull out [Pull out]</option>
          <option value="[Pan left] slow pan left" data-i18n="cam_pan_left">Pan left [Pan left]</option>
          <option value="[Pan right] slow pan right" data-i18n="cam_pan_right">Pan right [Pan right]</option>
          <option value="[Truck left] smooth horizontal truck left" data-i18n="cam_truck_left">Truck left [Truck left]</option>
          <option value="[Truck right] smooth horizontal truck right" data-i18n="cam_truck_right">Truck right [Truck right]</option>
          <option value="[Pedestal up] vertical pedestal rise up" data-i18n="cam_ped_up">Pedestal up [Pedestal up]</option>
          <option value="[Pedestal down] vertical pedestal lower down" data-i18n="cam_ped_down">Pedestal down [Pedestal down]</option>
          <option value="[Tilt up] camera tilt up" data-i18n="cam_tilt_up">Tilt up [Tilt up]</option>
          <option value="[Tilt down] camera tilt down" data-i18n="cam_tilt_down">Tilt down [Tilt down]</option>
          <option value="[Zoom in] smooth optical zoom in" data-i18n="cam_zoom_in">Zoom in [Zoom in]</option>
          <option value="[Zoom out] smooth optical zoom out" data-i18n="cam_zoom_out">Zoom out [Zoom out]</option>
          <option value="[Tracking shot] tracking shot following the subject" data-i18n="cam_tracking">Tracking shot [Tracking shot]</option>
          <option value="[Shake] handheld slight camera shake" data-i18n="cam_shake">Shake / Handheld [Shake]</option>
          <option value="orbiting arc shot circling around the subject" data-i18n="cam_orbit">Orbit / Arc shot</option>
          <option value="low angle looking up" data-i18n="cam_low">Low angle</option>
          <option value="high angle looking down" data-i18n="cam_high">High angle</option>
          <option value="dutch angle tilted horizon" data-i18n="cam_dutch">Dutch angle</option>
          <option value="whip pan fast transition" data-i18n="cam_whip">Whip pan</option>
          <option value="dynamic FPV drone fly-through" data-i18n="cam_fpv">FPV fly-through</option>
        </select>
      </div>
      <div style="margin-top:12px">
        <label data-i18n="effects">Screen effects</label>
        <select id="effects">
          <option value="" data-i18n="fx_none">None</option>
          <option value="film grain" data-i18n="fx_grain">Film grain</option>
          <option value="light leak" data-i18n="fx_leak">Light leak</option>
          <option value="anamorphic lens flare" data-i18n="fx_flare">Anamorphic lens flare</option>
          <option value="vignette" data-i18n="fx_vignette">Vignette</option>
          <option value="chromatic aberration" data-i18n="fx_ca">Chromatic aberration</option>
          <option value="shallow depth of field, bokeh background" data-i18n="fx_bokeh">Bokeh / Shallow DOF</option>
          <option value="rack focus transition" data-i18n="fx_rack">Rack focus</option>
          <option value="soft dreamy bloom glow" data-i18n="fx_bloom">Dreamy bloom / Soft glow</option>
          <option value="motion blur" data-i18n="fx_blur">Motion blur</option>
          <option value="slow motion" data-i18n="fx_slow">Slow motion</option>
          <option value="speed ramp" data-i18n="fx_ramp">Speed ramp</option>
          <option value="time-lapse acceleration" data-i18n="fx_timelapse">Time-lapse</option>
          <option value="bullet time freeze-frame orbit" data-i18n="fx_bullet">Bullet time</option>
          <option value="volumetric god rays lighting" data-i18n="fx_godrays">Volumetric god rays</option>
          <option value="dramatic rim lighting and high contrast" data-i18n="fx_rim">Dramatic rim lighting</option>
          <option value="neon cyberpunk glow reflections" data-i18n="fx_neon">Neon glow reflections</option>
          <option value="subtle digital glitch distortion" data-i18n="fx_glitch">Digital glitch</option>
        </select>
      </div>
    </div>
    <div class="logo-area">
      <img class="logo" src="/logo/logo.png" alt="Liornyx" onerror="this.outerHTML='<div style=\\'color:#666;font-size:11px\\'>logo missing</div>'">
    </div>
  </div>
  <div class="panel">
    <label data-i18n="modelPath">GGUF model path</label>
    <input type="text" id="model" value="models\Qwen3.8-27B-Uncensored-IQ4_XS.gguf">
    <div class="hint" data-i18n="modelHint">Path to your Qwen GGUF file (relative to the app folder).</div>
    <label style="margin-top:10px" data-i18n="mmprojPath">mmproj path (for vision)</label>
    <input type="text" id="mmproj" value="models\mmproj-Qwen3.8-27B-Uncensored-f16.gguf">
    <div class="hint" data-i18n="mmprojHint">Required for the model to see images.</div>
    <label style="margin-top:14px" data-i18n="promptType">1. Prompt type</label>
    <select id="mode">
      <option value="rf" data-i18n="mode_rf">Reference-to-video + audio (RF2VA)</option>
      <option value="t" data-i18n="mode_t">Text-only (FL2VA)</option>
      <option value="i" data-i18n="mode_i">First frame (I2VA)</option>
      <option value="flf" data-i18n="mode_flf">First + last frame (FLF2VA)</option>
    </select>
    <div class="hint" id="modeHint">Upload up to 9 reference images (characters, objects, setting).</div>
    <label style="margin-top:14px" data-i18n="ideaLabel">Idea / direction (optional)</label>
    <textarea id="idea" data-i18n-placeholder="ideaPh" placeholder="e.g. she smiles and walks toward the camera, slow dolly-in, moody neon feel"></textarea>
    <label style="margin-top:14px" data-i18n="shotsLabel">Shots Idea / direction (optional)</label>
    <textarea id="shotsText" data-i18n-placeholder="shotsPh" placeholder="Describe what happens in this shot" style="min-height:80px"></textarea>
    <button type="button" id="addShot" data-i18n="addShot" style="margin-top:6px;background:#3a3a3c;color:#fff;border:none;border-radius:6px;padding:6px 12px;font-size:12px;cursor:pointer">+ Add Shot</button>
    <label style="margin-top:14px" data-i18n="audioLabel">Audio, lyrics or dialogue (optional)</label>
    <textarea id="audio" data-i18n-placeholder="audioPh" placeholder="Paste lyrics or spoken lines, or describe the sound/music you want"></textarea>
  </div>
  <div class="panel right">
    <div class="right-header">
      <label data-i18n="output">Output</label>
      <button type="button" class="lang-btn" id="langToggle">EN / 繁中</button>
    </div>
    <div class="output" id="output"></div>
  </div>
</div>
<div class="bottom">
  <button class="btn" id="generateBtn" data-i18n="generateBtn">Generate prompts</button>
  <div class="status" id="status"></div>
</div>
<script>
const I18N = {
  en: {
    title: "Liornyx H3 Prompt Generator",
    langBtn: "中文",
    refImages: "Reference images",
    dropzone: "Click or drop image",
    variations: "Variations",
    camera: "Camera",
    cam_none: "None",
    cam_static: "Static shot [Static shot]",
    cam_push_in: "Push in / Dolly-in [Push in]",
    cam_pull_out: "Pull out / Dolly-out [Pull out]",
    cam_pan_left: "Pan left [Pan left]",
    cam_pan_right: "Pan right [Pan right]",
    cam_truck_left: "Truck left [Truck left]",
    cam_truck_right: "Truck right [Truck right]",
    cam_ped_up: "Pedestal up [Pedestal up]",
    cam_ped_down: "Pedestal down [Pedestal down]",
    cam_tilt_up: "Tilt up [Tilt up]",
    cam_tilt_down: "Tilt down [Tilt down]",
    cam_zoom_in: "Zoom in [Zoom in]",
    cam_zoom_out: "Zoom out [Zoom out]",
    cam_tracking: "Tracking shot [Tracking shot]",
    cam_shake: "Shake / Handheld [Shake]",
    cam_orbit: "Orbit / Arc shot",
    cam_low: "Low angle",
    cam_high: "High angle",
    cam_dutch: "Dutch angle",
    cam_whip: "Whip pan",
    cam_fpv: "FPV fly-through",
    effects: "Screen effects",
    fx_none: "None",
    fx_grain: "Film grain",
    fx_leak: "Light leak",
    fx_flare: "Anamorphic lens flare",
    fx_vignette: "Vignette",
    fx_ca: "Chromatic aberration",
    fx_bokeh: "Bokeh / Shallow DOF",
    fx_rack: "Rack focus",
    fx_bloom: "Dreamy bloom / Soft glow",
    fx_blur: "Motion blur",
    fx_slow: "Slow motion",
    fx_ramp: "Speed ramp",
    fx_timelapse: "Time-lapse",
    fx_bullet: "Bullet time",
    fx_godrays: "Volumetric god rays",
    fx_rim: "Dramatic rim lighting",
    fx_neon: "Neon glow reflections",
    fx_glitch: "Digital glitch",
    modelPath: "GGUF model path",
    modelHint: "Path to your Qwen GGUF file (relative to the app folder).",
    mmprojPath: "mmproj path (for vision)",
    mmprojHint: "Required for the model to see images.",
    promptType: "1. Prompt type",
    mode_rf: "Reference-to-video + audio (RF2VA)",
    mode_t: "Text-only (FL2VA)",
    mode_i: "First frame (I2VA)",
    mode_flf: "First + last frame (FLF2VA)",
    hint_rf: "Upload up to 9 reference images (characters, objects, setting).",
    hint_t: "No images needed. Describe your idea below.",
    hint_i: "Upload exactly 1 image — the first frame.",
    hint_flf: "Upload exactly 2 images: first frame, then last frame.",
    ideaLabel: "Idea / direction (optional)",
    ideaPh: "e.g. she smiles and walks toward the camera, slow dolly-in, moody neon feel",
    shotsLabel: "Shots Idea / direction (optional)",
    shotsPh: "Describe what happens in this shot",
    addShot: "+ Add Shot",
    audioLabel: "Audio, lyrics or dialogue (optional)",
    audioPh: "Paste lyrics or spoken lines, or describe the sound/music you want",
    output: "Output",
    generateBtn: "Generate prompts",
    copy: "Copy",
    starting: "Starting...",
    startingGen: "Starting generation...",
    generating: "Generating...",
    done: "Done.",
    copied: "Copied.",
    stopped: "Stopped",
    connLost: "Connection lost",
    cancelReq: "Cancel requested..."
  },
  zh: {
    title: "Liornyx H3 提示詞生成器",
    langBtn: "English",
    refImages: "參考圖片",
    dropzone: "點擊或拖曳圖片至此",
    variations: "生成數量",
    camera: "鏡頭運動",
    cam_none: "無",
    cam_static: "固定鏡頭 [Static shot]",
    cam_push_in: "前推鏡頭 [Push in]",
    cam_pull_out: "後拉鏡頭 [Pull out]",
    cam_pan_left: "左搖鏡頭 [Pan left]",
    cam_pan_right: "右搖鏡頭 [Pan right]",
    cam_truck_left: "左橫移 [Truck left]",
    cam_truck_right: "右橫移 [Truck right]",
    cam_ped_up: "垂直升鏡 [Pedestal up]",
    cam_ped_down: "垂直降鏡 [Pedestal down]",
    cam_tilt_up: "上仰鏡頭 [Tilt up]",
    cam_tilt_down: "下俯鏡頭 [Tilt down]",
    cam_zoom_in: "拉近變焦 [Zoom in]",
    cam_zoom_out: "拉遠變焦 [Zoom out]",
    cam_tracking: "跟拍鏡頭 [Tracking shot]",
    cam_shake: "手持震動 [Shake]",
    cam_orbit: "環繞運鏡 (Orbit / Arc)",
    cam_low: "低角度仰拍",
    cam_high: "高角度俯拍",
    cam_dutch: "荷蘭傾斜角 (Dutch angle)",
    cam_whip: "急搖轉場 (Whip pan)",
    cam_fpv: "FPV 穿越運鏡",
    effects: "畫面特效",
    fx_none: "無",
    fx_grain: "膠片顆粒",
    fx_leak: "漏光效果",
    fx_flare: "變形寬銀幕眩光 (Lens flare)",
    fx_vignette: "暗角",
    fx_ca: "色差",
    fx_bokeh: "淺景深散景 (Bokeh)",
    fx_rack: "移焦切換 (Rack focus)",
    fx_bloom: "柔焦光暈 (Bloom)",
    fx_blur: "動態模糊",
    fx_slow: "慢動作",
    fx_ramp: "變速抽幀",
    fx_timelapse: "縮時攝影 (Time-lapse)",
    fx_bullet: "子彈時間 (Bullet time)",
    fx_godrays: "體積光／丁達爾光束",
    fx_rim: "戲劇性輪廓光",
    fx_neon: "霓虹反光與賽博光影",
    fx_glitch: "數位故障 (Glitch)",
    modelPath: "GGUF 模型路徑",
    modelHint: "Qwen GGUF 模型檔案路徑（相對於程式資料夾）。",
    mmprojPath: "mmproj 路徑（視覺辨識用）",
    mmprojHint: "模型辨識圖片時必填。",
    promptType: "1. 提示詞類型",
    mode_rf: "參考圖生影片 + 音訊 (RF2VA)",
    mode_t: "純文字生影片 (FL2VA)",
    mode_i: "首幀生影片 (I2VA)",
    mode_flf: "首尾幀生影片 (FLF2VA)",
    hint_rf: "最多可上傳 9 張參考圖片（角色、物件、場景）。",
    hint_t: "不需上傳圖片，請在下方描述您的構想。",
    hint_i: "請上傳剛好 1 張圖片作為首幀。",
    hint_flf: "請上傳剛好 2 張圖片：先首幀、後尾幀。",
    ideaLabel: "整體構想 / 方向（選填）",
    ideaPh: "例如：她微笑著走向鏡頭，緩慢推進，霓虹氛圍感",
    shotsLabel: "分鏡構想 / 動作描述（選填）",
    shotsPh: "描述這個鏡頭中發生的動作",
    addShot: "+ 新增分鏡",
    audioLabel: "音訊、歌詞或對白（選填）",
    audioPh: "貼上歌詞或台詞，或描述想要的音效／配樂",
    output: "輸出結果",
    generateBtn: "生成提示詞",
    copy: "複製",
    starting: "啟動中...",
    startingGen: "開始生成...",
    generating: "生成中...",
    done: "完成。",
    copied: "已複製。",
    stopped: "已停止",
    connLost: "連線中斷",
    cancelReq: "正在取消..."
  }
};
let curLang = localStorage.getItem("h3_lang") || ((navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en");
const t = k => (I18N[curLang] && I18N[curLang][k]) || I18N.en[k] || k;
const dropzone=document.getElementById("dropzone"), fileInput=document.getElementById("fileInput");
const generateBtn=document.getElementById("generateBtn"), statusEl=document.getElementById("status"), outputEl=document.getElementById("output");
const modeEl=document.getElementById("mode"), modeHint=document.getElementById("modeHint"), langToggle=document.getElementById("langToggle");
let selected=[], shotCount=0;
function applyLang(lang){
  curLang = lang;
  localStorage.setItem("h3_lang", lang);
  document.documentElement.lang = lang === "zh" ? "zh-Hant" : "en";
  document.title = t("title");
  langToggle.textContent = t("langBtn");
  document.querySelectorAll("[data-i18n]").forEach(el => {
    if (el === dropzone && selected.length > 0) return;
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach(el => {
    el.placeholder = t(el.dataset.i18nPlaceholder);
  });
  modeHint.textContent = t("hint_" + modeEl.value);
  outputEl.querySelectorAll(".copy-btn").forEach(btn => { btn.textContent = t("copy"); });
}
langToggle.onclick = () => applyLang(curLang === "zh" ? "en" : "zh");
applyLang(curLang);
const shotsText=document.getElementById("shotsText"), addShotBtn=document.getElementById("addShot");
addShotBtn.onclick=()=>{
  shotCount++;
  const line=`[Shot ${shotCount}] At 00:00.000 `;
  shotsText.value = shotsText.value ? shotsText.value.trim() + "\n" + line : line;
  shotsText.focus();
  shotsText.setSelectionRange(shotsText.value.length, shotsText.value.length);
};
modeEl.onchange=()=>{ modeHint.textContent=t("hint_" + modeEl.value); };
dropzone.onclick=()=>fileInput.click();
dropzone.ondragover=e=>{e.preventDefault();dropzone.style.borderColor="#ff6b35"};
dropzone.ondragleave=()=>dropzone.style.borderColor="";
dropzone.ondrop=e=>{e.preventDefault();dropzone.style.borderColor="";addFiles(e.dataTransfer.files)};
fileInput.onchange=()=>addFiles(fileInput.files);
function addFiles(list){
  for(const f of list){ if(f.type.startsWith("image/")&&selected.length<9) selected.push(f); }
  if(selected.length){
    const img=document.createElement("img");
    img.src=URL.createObjectURL(selected[0]);
    dropzone.innerHTML="";
    dropzone.appendChild(img);
  }
}
generateBtn.onclick=async()=>{
  generateBtn.disabled=true; statusEl.textContent=t("starting"); outputEl.textContent="";
  const imgs=await Promise.all(selected.map(f=>new Promise(r=>{ const rd=new FileReader(); rd.onload=()=>r(rd.result.split(",")[1]); rd.readAsDataURL(f); })));
  const shotsTextVal=document.getElementById("shotsText").value.trim();
  const camera=document.getElementById("camera").value;
  const effects=document.getElementById("effects").value;
  await fetch("/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({
    model:document.getElementById("model").value.trim(),
    mmproj:document.getElementById("mmproj").value.trim(),
    mode:modeEl.value,
    variations:+document.getElementById("variations").value,
    idea:document.getElementById("idea").value.trim(),
    audio:document.getElementById("audio").value.trim(),
    shotsText:shotsTextVal,
    camera,
    effects,
    images:imgs
  })});
  const es=new EventSource("/progress");
  es.onmessage=e=>{
    const msg=JSON.parse(e.data);
    if(msg.type==="status"){
      const s=msg.data;
      statusEl.textContent = s==="Starting generation..." ? t("startingGen") : s==="Cancel requested..." ? t("cancelReq") : s;
    }
    if(msg.type==="token"){ outputEl.textContent=msg.data; outputEl.scrollTop=outputEl.scrollHeight; statusEl.textContent=t("generating"); }
    if(msg.type==="done"){
      es.close(); statusEl.textContent=t("done");
      try {
        const parts=JSON.parse(msg.data);
        outputEl.innerHTML="";
        parts.forEach(([label,text])=>{
          const div=document.createElement("div"); div.className="variation";
          const escaped=text.replace(/[&<>]/g,c=>({'&':'&','<':'<','>':'>'}[c]));
          div.innerHTML=`<h3>${label} <button class="copy-btn">${t("copy")}</button></h3><pre style="white-space:pre-wrap;margin:0">${escaped}</pre>`;
          div.querySelector(".copy-btn").onclick=()=>{ navigator.clipboard.writeText(text); statusEl.textContent=t("copied"); };
          outputEl.appendChild(div);
        });
      } catch(_){ 
        outputEl.textContent=msg.data; 
        const btn=document.createElement("button"); btn.className="copy-btn"; btn.textContent=t("copy"); btn.style.marginTop="8px";
        btn.onclick=()=>{ navigator.clipboard.writeText(msg.data); statusEl.textContent=t("copied"); };
        outputEl.appendChild(btn);
      }
      generateBtn.disabled=false;
    }
    if(msg.type==="cancelled"||msg.type==="error"){
      es.close(); statusEl.textContent=msg.data||t("stopped"); generateBtn.disabled=false;
    }
  };
  es.onerror=()=>{ es.close(); statusEl.textContent=t("connLost"); generateBtn.disabled=false; };
};
</script>
</body>
</html>"""

clients = []
lock = threading.Lock()
def broadcast(t, d):
    p = json.dumps({"type": t, "data": d})
    with lock:
        for q in list(clients):
            try: q.put(p)
            except: clients.remove(q)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML.encode())
        elif self.path.startswith("/logo/"):
            from pathlib import Path
            fpath = Path(__file__).parent / self.path.lstrip("/")
            if fpath.exists() and fpath.is_file():
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                self.wfile.write(fpath.read_bytes())
            else:
                self.send_error(404)
        elif self.path == "/progress":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            import queue
            q = queue.Queue()
            with lock: clients.append(q)
            try:
                while True:
                    try:
                        self.wfile.write(f"data: {q.get(timeout=15)}\n\n".encode())
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except Exception:
                pass
            finally:
                with lock:
                    if q in clients: clients.remove(q)
        else:
            self.send_error(404)
    def do_POST(self):
        global _cancel
        if self.path == "/cancel":
            _cancel = True
            broadcast("status", "Cancel requested...")
            self.send_response(200)
            self.end_headers()
            return
        if self.path != "/generate":
            self.send_error(404)
            return
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')
        def run():
            try:
                instr = build_instruction(
                    data["mode"], data["variations"], data.get("idea",""), data.get("audio",""),
                    data.get("shotsText"), data.get("camera"), data.get("effects")
                )
                text = generate_stream(
                    resolve_path(data["model"]),
                    resolve_path(data.get("mmproj", "")),
                    instr,
                    data.get("images") or [],
                    broadcast,
                )
                if text:
                    broadcast("done", json.dumps(parse_variations(text)))
            except Exception as e:
                print("[ERROR]", e)
                broadcast("error", str(e))
        threading.Thread(target=run, daemon=True).start()

if __name__ == "__main__":
    print("MiniMax H3 Prompt Generator")
    print("Open http://localhost:7860")
    import webbrowser
    threading.Timer(1.5, lambda: webbrowser.open("http://localhost:7860")).start()
    HTTPServer(("127.0.0.1", 7860), Handler).serve_forever()
