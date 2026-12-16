import base64,html
from pathlib import Path

CSS = """
.local-hero{box-sizing:border-box;display:grid;grid-template-columns:minmax(0,1.4fr) minmax(245px,1fr) 120px;align-items:center;gap:20px;padding:25px 28px;border:1px solid #334a6b;border-radius:18px;background:linear-gradient(135deg,#0b1220,#172554);font:16px/1.5 system-ui;color:#dbeafe}
.local-hero span{font-size:12px;letter-spacing:.17em;font-weight:800;color:#f5b942}
.local-hero h1,.local-hero b{color:#f5b942!important}
.local-hero h1{font:750 clamp(27px,3vw,41px)/1.1 system-ui;margin:7px 0}
.local-hero a{display:inline-block;color:#9dcbff!important;text-decoration:underline;margin:6px 12px 0 0;font-size:14px}
.local-hero a:focus-visible{outline:3px solid #f5b942}
.local-hero strong{font-size:clamp(20px,2vw,26px);line-height:1.25;text-align:center;color:#f4f7fc}
.local-hero img{width:120px;height:120px;object-fit:contain}
.gradio-container textarea,.gradio-container input[type=text]{background:#111e32!important;color:#f4f7fc!important;caret-color:#f5b942}
.gradio-container textarea::placeholder,.gradio-container input::placeholder{color:#bdcce0!important;opacity:1}
@media(max-width:800px){.local-hero{grid-template-columns:1fr 72px;gap:10px;padding:16px}.local-hero img{grid-area:1/2;width:72px;height:72px}.local-hero strong{grid-column:1/-1}}
"""
def banner(title,copy):
    logo=base64.b64encode(Path(__file__).with_name('ggf-brain-logo.png').read_bytes()).decode()
    return f"""<header class="local-hero"><div><span>GET GOING FAST · LOCAL AI</span>
    <h1>{html.escape(title)}</h1>{html.escape(copy)}<br>
    <a href="https://getgoingfast.pro/" target="_blank" rel="noopener">GetGoingFast.pro ↗</a>
    <a href="https://youtube.com/@theaihobbyguy" target="_blank" rel="noopener">TheAIHobbyGuy ↗</a></div>
    <strong>Your Time Is Limited.<br><b>Get Going Fast.</b></strong>
    <img src="data:image/png;base64,{logo}" alt="Get Going Fast brain logo"></header>"""
