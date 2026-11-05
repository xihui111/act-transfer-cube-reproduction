#!/usr/bin/env python3
"""Offline presentation only: saved videos + text cards. No model, simulator or clocks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'deliverables/ACT-transfer-cube-presentation-v1'
W,H,FPS=1280,720,25
sys.dont_write_bytecode=True

def require(value,message):
    if not value:raise ValueError(message)

def read(path):return json.loads(Path(path).read_text())

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def new_json(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')

def unused(path):
    path=Path(path).absolute()
    require(not path.exists() and not path.is_symlink(),'Output exists; preserve it and use a new version')
    for p in [path,*path.parents]:require(not p.is_symlink(),'Symlink output forbidden')
    require(path.is_relative_to(ROOT/'outputs'),'Output must be inside project outputs')
    return path

def spec_check(spec):
    require(spec['fps']==FPS and spec['size']==[W,H],'Unexpected output format')
    require(sum(s['seconds'] for s in spec['scenes'])==105,'Expected105 seconds')
    require(len(spec['scenes'])==7,'Expected7 scenes')
    for s in spec['scenes']:
        require(s['kind'] in ['card','single','pair'],'Unknown scene kind')
        require(s['seconds']>0 and s['seconds']*FPS==int(s['seconds']*FPS),'Fractional frame count')
        require(len(s['caption'])<=3 and len(s['body'])<=6,'Too much text for frame')

def preflight():
    spec=read(PACKAGE/'video_spec.json');spec_check(spec)
    for rel,digest in spec['sources'].items():
        p=(ROOT/rel).resolve();require(p.is_relative_to(ROOT) and p.is_file(),'Missing/outside source: '+rel)
        require(sha(p)==digest,'Source SHA differs: '+rel)
    font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
    require(font.is_file(),'Chinese font missing: '+str(font))
    require(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg/ffprobe missing')
    encoders=subprocess.run(['ffmpeg','-hide_banner','-encoders'],capture_output=True,text=True,check=True).stdout
    require('libx264' in encoders,'CPU libx264 encoder unavailable')
    import cv2
    from PIL import ImageFont
    ImageFont.truetype(str(font),32)
    videos={}
    for rel in spec['sources']:
        if not rel.endswith('.mp4'):continue
        cap=cv2.VideoCapture(str(ROOT/rel))
        try:
            require(cap.isOpened(),'Video cannot open: '+rel)
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));require(count==400,'Expected400 source frames')
            for index in [0,199,399]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
                require(ok and frame.shape==(480,640,3),'Cannot decode source sample frame')
            videos[rel]={'frames':count,'stored_fps':cap.get(cv2.CAP_PROP_FPS),'size':[640,480]}
        finally:cap.release()
    return spec,{'status':'DAY7_DEMO_CHECK_PASSED','source_sha256_files_checked':len(spec['sources']),
                 'duration_seconds':105,'output_frames':2625,'fps':FPS,'size':[W,H],
                 'videos':videos,'font':str(font),'video_export_started':False,
                 'audio':'silent; Chinese text is burned into frames; narration script supplied separately',
                 'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False}

def base(scene,number):
    from PIL import Image,ImageDraw,ImageFont
    im=Image.new('RGB',(W,H),(15,23,42));draw=ImageDraw.Draw(im)
    def text(x,y,value,size=30,color='#e2e8f0'):
        font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',size)
        box=draw.textbbox((x,y),value,font=font)
        require(box[2]<=W-36,'Text exceeds frame width: '+value)
        draw.text((x,y),value,font=font,fill=color)
    text(48,26,'ACT / Transfer Cube · 原版方法复现与工程验证',23,'#38bdf8')
    text(48,75,scene['title'],38)
    draw.line((48,139,1232,139),fill='#334155',width=2)
    if scene['kind']=='card':
        for i,line in enumerate(scene['body']):text(60,173+i*59,line,29)
    else:
        for i,line in enumerate(scene['body']):text(48,150+i*31,line,21,'#94a3b8')
    for i,line in enumerate(scene['caption']):text(48,578+i*34,line,24,'#f8fafc')
    text(48,684,'离线已有素材剪辑 · 播放时长不代表推理速度 · 无新增实验',19,'#94a3b8')
    text(1115,684,f'{number+1} / 7',19,'#94a3b8')
    return im

class Reader:
    def __init__(self,relative):
        import cv2
        self.cv2=cv2;self.cap=cv2.VideoCapture(str(ROOT/relative));self.index=-1;self.frame=None
        require(self.cap.isOpened(),'Source open failed')
    def at(self,index):
        while self.index<index:
            ok,self.frame=self.cap.read();require(ok,'Source video ended early');self.index+=1
        return self.cv2.cvtColor(self.frame,self.cv2.COLOR_BGR2RGB)
    def close(self):self.cap.release()

def video_frame(scene,number,frame_index,readers):
    from PIL import Image,ImageDraw,ImageFont
    im=base(scene,number)
    end=frame_index>=15*FPS
    # Source frame t is the observation after t actions; final PNG is after action400.
    step=400 if end else round(frame_index*399/(15*FPS-1))
    labels=scene['clips'];paired=len(labels)==2
    for j,clip in enumerate(labels):
        image=Image.open(ROOT/clip['final']).convert('RGB') if end else Image.fromarray(readers[j].at(step))
        size=(432,324) if paired else (480,360)
        image=image.resize(size,Image.Resampling.LANCZOS)
        x=(145+j*588) if paired else 400;y=215 if paired else 195
        im.paste(image,(x,y));draw=ImageDraw.Draw(im)
        font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',22)
        draw.text((x if paired else 48,184 if paired else 394),clip['label'],font=font,fill='#38bdf8')
    draw=ImageDraw.Draw(im);font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',20)
    draw.text((48,548 if paired else 245),f'已执行动作：{step}/400',font=font,fill='#e2e8f0')
    draw.text((440 if paired else 48,548 if paired else 280),f'仿真时间：{step*.02:.2f} 秒',font=font,fill='#94a3b8')
    if not paired:
        draw.text((48,320),'state_id = 000',font=font,fill='#e2e8f0')
        draw.text((48,355),'chunk；4次模型调用/回合',font=font,fill='#e2e8f0')
    return im

def previews(spec,directory):
    directory=Path(directory);require(not directory.exists(),'Preview directory exists')
    directory.mkdir(parents=True)
    from PIL import Image
    sheet=Image.new('RGB',(960,1080),'#0f172a')
    for i,scene in enumerate(spec['scenes']):
        readers=[]
        try:
            if scene['kind']=='card':im=base(scene,i)
            else:
                readers=[Reader(c['video']) for c in scene['clips']]
                im=video_frame(scene,i,10*FPS,readers)
            im.save(directory/f'scene-{i+1:02}.png')
            sheet.paste(im.resize((480,270)),((i%2)*480,(i//2)*270))
        finally:
            for reader in readers:reader.close()
    sheet.save(directory/'contact-sheet.png')
    print(json.dumps({'status':'DAY7_DEMO_STILL_PREVIEWS_CREATED','preview_dir':str(directory),'video_export_started':False},ensure_ascii=False))

def build(spec,check,output):
    output=unused(output);output.mkdir(parents=True,exist_ok=False)
    process=None
    try:
        new_json(output/'preflight.json',check)
        command=['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                 '-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264',
                 '-preset','veryfast','-crf','20','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'demo.mp4')]
        print('DAY7_DEMO_EXPORT_REQUESTED: saved footage only; CPU encoding; no experiments',flush=True)
        count=0
        with (output/'ffmpeg.log').open('x') as log:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log,stdout=subprocess.DEVNULL)
            for i,scene in enumerate(spec['scenes']):
                readers=[]
                try:
                    if scene['kind']=='card':payload=base(scene,i).tobytes()
                    else:readers=[Reader(c['video']) for c in scene['clips']]
                    for t in range(int(scene['seconds']*FPS)):
                        data=payload if scene['kind']=='card' else video_frame(scene,i,t,readers).tobytes()
                        process.stdin.write(data);count+=1
                    print(f'SCENE {i+1}/7; written {count}/2625 frames',flush=True)
                finally:
                    for reader in readers:reader.close()
            process.stdin.close();require(process.wait()==0,'ffmpeg failed; see ffmpeg.log')
        require(count==2625,'Frame count differs')
        require(all(sha(ROOT/p)==v for p,v in spec['sources'].items()),'Source changed during export')
        new_json(output/'summary.json',{'status':'DAY7_DEMO_EXPORTED','frames_written':count,'fps':FPS,
                 'duration_seconds':count/FPS,'size':[W,H],'codec':'H.264/libx264 CPU','audio_present':False,
                 'report_sha256':sha(PACKAGE/'PROJECT_REPORT.md'),'spec_sha256':sha(PACKAGE/'video_spec.json'),
                 'export_tool_sha256':sha(Path(__file__)),'sources':spec['sources'],'sources_unchanged':True,
                 'playback_schedule':'Source observations0..399 uniformly sampled to375 playback frames over15s, then action400 final PNG held1s; not runtime speed',
                 'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False})
        new_json(output/'manifest.json',{'files':{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}})
        print('DAY7_DEMO_EXPORTED: run --check-results next',flush=True)
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate();process.wait()
        if not (output/'FAILED.json').exists():new_json(output/'FAILED.json',{'status':'DAY7_DEMO_EXPORT_FAILED','error':str(error),'partial_output_preserved':True})
        raise

def check_results(output):
    output=Path(output).resolve();require(not (output/'FAILED.json').exists(),'Failed export retained')
    require(not output.is_symlink(),'Symlink result forbidden')
    manifest=read(output/'manifest.json');wanted={'preflight.json','summary.json','ffmpeg.log','demo.mp4'}
    require(set(manifest['files'])==wanted,'Unexpected manifest members')
    require({p.name for p in output.iterdir()}==wanted|{'manifest.json'},'Missing/extra output member')
    for name,digest in manifest['files'].items():
        p=output/name;require(p.is_file() and not p.is_symlink(),'Invalid result file')
        require(sha(p)==digest,'Output SHA differs: '+name)
    summary=read(output/'summary.json');require(summary['status']=='DAY7_DEMO_EXPORTED' and summary['sources_unchanged'] is True,'Incomplete export')
    require(summary['new_training_started'] is False and summary['new_rollouts_executed']==0 and summary['new_timing_measured'] is False,'Unexpected experiment')
    probe=json.loads(subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(output/'demo.mp4')],capture_output=True,text=True,check=True).stdout)
    streams=probe['streams'];require(len(streams)==1 and streams[0]['codec_type']=='video','Expected silent video')
    stream=streams[0];require(stream['codec_name']=='h264' and stream['width']==W and stream['height']==H and stream['pix_fmt']=='yuv420p','Unexpected codec/format')
    numerator,denominator=map(int,stream['avg_frame_rate'].split('/'));require(numerator/denominator==FPS,'Unexpected FPS')
    require(abs(float(probe['format']['duration'])-105)<.05 and int(stream['nb_frames'])==2625,'Unexpected duration/frame count')
    import cv2
    cap=cv2.VideoCapture(str(output/'demo.mp4'));decoded=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            require(frame.shape==(H,W,3) and float(frame.mean())>3,'Invalid/black exported frame')
            decoded+=1
    finally:cap.release()
    require(decoded==2625,'Full video decode incomplete')
    require(summary['frames_written']==decoded and summary['fps']==FPS and summary['duration_seconds']==105 and summary['size']==[W,H],'Summary/video mismatch')
    return {'status':'DAY7_DEMO_RESULTS_CHECK_PASSED','frames_fully_decoded':decoded,'duration_seconds':105,
            'size':[W,H],'fps':FPS,'codec':'h264','audio_present':False,'source_assets_needed_for_this_result_check':False,
            'human_content_and_caption_review_required':True,'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only',action='store_true');mode.add_argument('--run',action='store_true')
    mode.add_argument('--preview-dir',type=Path);mode.add_argument('--check-results',type=Path)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/DEMO-D7-C-v1')
    args=parser.parse_args()
    if args.check_results:
        print(json.dumps(check_results(args.check_results),ensure_ascii=False,indent=2));return
    spec,check=preflight()
    if args.preview_dir:previews(spec,args.preview_dir)
    elif args.run:build(spec,check,args.output_dir)
    else:
        unused(args.output_dir)
        check.update(output_dir=str(args.output_dir),output_created=False)
        print(json.dumps(check,ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(f'ERROR: {type(error).__name__}: {error}',file=sys.stderr);sys.exit(1)
