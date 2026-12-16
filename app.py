"""ARP-X setup and editor entry for Windows."""
import os,sys,time,subprocess,shutil,threading,json,hashlib,venv,atexit
from pathlib import Path
import requests,gradio as gr,branding
from huggingface_hub import get_token
from filelock import FileLock
from arpx.paths import APP_ROOT,APP_DIR,MODELS_DIR,VENV_PYTHON,SETTINGS_FILE
APP_DIR_GGF=Path(__file__).resolve().parent
SOURCE='c8d338aadff88aeffdd26796e8cec60e36a76138'
MODELS=MODELS_DIR
manifest=json.loads((APP_DIR_GGF/'models.json').read_bytes())
lock=threading.RLock()
proc=None
def environment():
    cache=APP_ROOT/'cache'
    cache.mkdir(exist_ok=True,parents=True)
    e={**os.environ,'PIP_CACHE_DIR':str(cache/'pip'),'PYTHONPATH':str(APP_DIR_GGF),'TEMP':str(cache),'TMP':str(cache),'PYTHONNOUSERSITE':'1','GIT_TERMINAL_PROMPT':'0','PYTHONUTF8':'1','SAM2_BUILD_CUDA':'0','TORCH_HOME':str(cache/'torch'),'XDG_CACHE_HOME':str(cache)}
    e.pop('ARPX_COMFY_DIR',None)
    e.pop('ARPX_MODEL_ROOTS',None)
    return e
def run(args):
    subprocess.run(args,env=environment(),cwd=APP_DIR_GGF,check=True)

def ensure_idle():
    if proc and proc.poll() is None:raise RuntimeError('Close the active editor before setup.')
def prep():
    with lock,FileLock(str(APP_DIR_GGF/'setup.lock'),timeout=1):
        ensure_idle()
        environment()
        if not VENV_PYTHON.is_file():venv.EnvBuilder(with_pip=True).create(str(VENV_PYTHON.parent.parent))
        if not (APP_DIR/'.git').is_dir():run(['git','init',APP_DIR])
        if not (APP_DIR/'ai_remaster_gui/__main__.py').is_file():
            run(['git','-C',APP_DIR,'fetch','--depth','1','https://github.com/dtaddis/ai-remaster-pipeline',SOURCE])
            run(['git','-C',APP_DIR,'checkout','--detach',SOURCE])
        if subprocess.check_output(['git','-C',APP_DIR,'rev-parse','HEAD'],text=True).strip()!=SOURCE:
            raise ValueError('The pipeline version differs. Existing files preserved.')
        run([VENV_PYTHON,'-m','arpx','setup','--skip-clone','--no-download'])
        return 'Engine prepared. Download the weights below.'
def release():
    ensure_idle()
def bind():
    run([VENV_PYTHON,'-m','arpx','setup','--skip-clone','--skip-deps','--no-download'])
def open_editor():
    global proc
    with lock,FileLock(str(APP_DIR_GGF/'setup.lock'),timeout=1):
        if proc and proc.poll() is None:return '[Return to the editor](http://127.0.0.1:7870)'
        if not VENV_PYTHON.is_file():return 'Prepare the engine in Settings first.'
        proc=subprocess.Popen([VENV_PYTHON,'-m','arpx','run'],cwd=APP_DIR_GGF,env=environment())
        return 'Opening the editor. Keep this launcher open and check the command window for the actual port and startup log.'
def diagnose():
    run([VENV_PYTHON,'-m','arpx','doctor'])
    return 'Diagnostics completed. See the command window for details.'


def download(token):
    with lock,FileLock(str(APP_DIR_GGF/'models.lock'),timeout=2):
        release()
        if not VENV_PYTHON.is_file():raise RuntimeError("Prepare engine first.")
        for row in manifest:
            dest=MODELS/row['path']
            dest.parent.mkdir(exist_ok=True,parents=True)
            size=row['size']
            part=dest.with_suffix(dest.suffix+'.part')
            if not dest.exists():
                n=part.stat().st_size if part.is_file() else 0
                if n<size:
                    if shutil.disk_usage(APP_DIR_GGF).free<size-n+2**30:raise ValueError('Insufficient free space for '+dest.name)
                    h={'Range':f'bytes={n}-'} if n else {}
                    secret=(token or '').strip() or get_token()
                    if secret:h['Authorization']='Bearer '+secret
                    url='https://huggingface.co/'+row['repo']+'/resolve/'+row['revision']+'/'+row['filename']
                    yield 'Downloading '+dest.name
                    with requests.get(url,headers=h,stream=True,timeout=120) as resp:
                        if resp.status_code in (401,403):raise ValueError('Check model access and read token.')
                        if resp.status_code!=(206 if n else 200) or (n and not resp.headers.get('Content-Range','').startswith(f'bytes {n}-')):
                            raise ValueError('Download unavailable or cannot resume. Kept partial file.')
                        with part.open('ab' if n else 'xb') as f:
                            for b in resp.iter_content(4194304):
                                f.write(b)
                                if f.tell()//(256<<20)>(f.tell()-len(b))//(256<<20):yield f'{dest.name}   {f.tell()/size:.1%}'
            target=dest if dest.exists() else part
            yield 'Checking '+dest.name
            with target.open('rb') as f:
                if target.stat().st_size!=size or hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:
                    raise ValueError('Checksum mismatch. Original preserved at '+str(target))
            if target==part:part.rename(dest)
        bind()
        yield 'All model files verified. Open ARP-X from Studio.'


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--no-browser',action='store_true')
    ap.add_argument('--port',type=int)
    args=ap.parse_args()
    with gr.Blocks(title='ARP-X Remaster Studio') as ui:
        gr.HTML(branding.banner('ARP-X Remaster Studio','Restore and reframe old footage using the AI Remaster Pipeline and its private ComfyUI engine.'))
        with gr.Tab('Studio'):
            gr.Markdown('Prepare the engine and models in Settings first. The desktop opens the remaster interface in a separate browser tab. Keep the command window open while jobs run.')
            status=gr.Markdown()
            gr.Button('Open ARP-X',variant='primary').click(open_editor,outputs=status)
            gr.Button('Check engine').click(diagnose,outputs=status)
        with gr.Tab('Settings'):
            gr.Markdown('**1. Install the engine** with Git for Windows and a current NVIDIA driver. This installs the pipeline, ComfyUI and third-party custom nodes in this app only. Watch the command window for progress.')
            result=gr.Markdown()
            gr.Button('Prepare engine').click(prep,outputs=result)
            gr.Markdown('**2. Prepare LTX and Qwen models** after the engine is ready. Use Oumoumad for LTX 2.3 outpainting. Other options, including the official adapter, may require extra downloads or approval on Hugging Face. Allow 90 GB for weights plus dependencies, node downloads and rendered video. Original model terms apply. Repeating this verifies existing files and resumes compatible downloads.')
            token=gr.Textbox(type='password',label='Optional Hugging Face read token')
            gr.Button('Download and check models',variant='primary').click(download,token,result)
    ui.launch(css=branding.CSS,server_name='127.0.0.1',server_port=args.port,inbrowser=not args.no_browser,show_error=True)
