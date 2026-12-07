"""Render a 16-second iOS-compatible H.264 movie from the offline D explorer.

Both case identities, all endpoint scores, and the 20-ms arrays are taken from
the same independent-confirmation report. No simulated interpolation is added.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from matplotlib import font_manager
import numpy as np
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent
W,H,FPS,SECONDS=1280,720,20,8
PAPER='#fafbf8'; INK='#142f31'; MUTED='#506263'; GRID='#dce6e2'; FILL='#e9f1ed'
COLORS=['#19665c','#365d9b','#ac502f']
SOURCE=['MIT measured','Locked model','Historical box']
CATEGORIES={'FP':'False pass', 'FN':'False reject','TP':'True pass','TN':'True rejection'}
VARIABLES=['Advance (mm)','Lateral displacement (mm)','Yaw change (deg)']
LIMITS=[[6,None],[-2,2],[-3,3]]
def fonts():
    reg=font_manager.findfont('DejaVu Sans');bold=font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold'))
    return {(size,b):ImageFont.truetype(bold if b else reg,size) for size in [14,15,16,17,18,19,20,21,22,23,24,26,28,30,34,37,42] for b in [False,True]}
F=fonts()


def put(d,xy,string,size,color=INK,b=False,anchor=None):
    d.text(xy,string,font=F[(size,b)],fill=color,anchor=anchor)


def bad_gates(vals):
    return [j for j,(y,(lo,hi)) in enumerate(zip(vals,LIMITS,strict=True)) if y<lo or (hi is not None and y>hi)]


def format_limit(j):
    return ['advance <6 mm','|lateral| >2 mm','|yaw| >3°'][j]


def chart(d,x,y,w,h,times,series,j,k):
    lo,hi=LIMITS[j];allvals=np.concatenate([a[:,j] for a in series])
    limlo=min(float(min(allvals)),0,lo);limhi=max(float(max(allvals)),hi if hi is not None else lo,1)
    pad=(limhi-limlo)*.12;lower,upper=limlo-pad,limhi+pad
    xx=lambda v:int(x+(w-1)*v/times[-1]);yy=lambda v:int(y+h-(h*(v-lower)/(upper-lower)))
    d.rectangle((x,y,x+w,y+h),fill='white')
    d.rectangle((x,yy(hi if hi is not None else upper),x+w,yy(lo)),fill=FILL)
    for val in [l for l in [lo,hi] if l is not None]:
        liney=yy(val)
        for xm in range(x,x+w,12):d.line((xm,liney,min(xm+6,x+w),liney),fill='#8ca599',width=2)
    d.line((x,y,x,y+h,x+w,y+h),fill='#718480',width=1)
    for line,cl in zip(series,COLORS,strict=True):
        pts=[(xx(t),yy(v)) for t,v in zip(times[:k+1],line[:k+1,j],strict=True)]
        if len(pts)>1:d.line(pts,fill=cl,width=3)
        dot=pts[-1];d.ellipse((dot[0]-3,dot[1]-3,dot[0]+3,dot[1]+3),fill=cl)
    put(d,(x,y-32),VARIABLES[j],22,b=True)
    put(d,(x-8,yy(hi if hi is not None else lo)),f'{hi if hi is not None else lo:g}',15,MUTED,anchor='rm')
    if hi is not None:put(d,(x-8,yy(lo)),f'{lo:g}',15,MUTED,anchor='rm')
    put(d,(x,y+h+3),'0',15,MUTED)
    put(d,(x+w,y+h+3),f'{times[-1]:.2f} s',15,MUTED,anchor='ra')


def outline(d,case,series,frame):
    left,top=46,183;cx,cy=235,309;z=2.04
    d.rounded_rectangle((left,top,left+390,top+244),radius=6,fill='#fdfefc',outline=GRID,width=2)
    for i,arr in enumerate(series):
        adv,lat,a=arr[frame,:3];theta=np.deg2rad(a);c,s=np.cos(theta),np.sin(theta)
        pts=[(round(cx+(lat+vx*c-vy*s)*z),round(cy+(-adv+vx*s+vy*c)*z))
             for vx,vy in [(-45,-45),(45,-45),(45,45),(-45,45),(-45,-45)]]
        for j in range(4):
            x0,y0=pts[j];x1,y1=pts[j+1];v=np.hypot(x1-x0,y1-y0)
            dash,space=[(v,0),(9,5),(3,5)][i]
            for a0 in np.arange(0,v,dash+space):
                a1=min(v,a0+dash)
                d.line((x0+(x1-x0)*a0/v,y0+(y1-y0)*a0/v,x0+(x1-x0)*a1/v,y0+(y1-y0)*a1/v),fill=COLORS[i],width=3)
    tf,tl=case['tip'][frame];x,y=cx+z*tl,cy-z*tf;r=z*4.75
    d.ellipse((x-r,y-r,x+r,y+r),fill='#273e41')
    d.line((63,409,104,409),fill='#35544d',width=3);put(d,(110,399),'20 mm',15,MUTED)


def frame(case,row,seq,total_frames,data):
    # Hold the last state before cutting so the complete endpoint table can be read.
    movie_time=seq/FPS
    progress=np.clip((movie_time-.30)/3.7,0,1)
    times=np.asarray(case['time']);series=[np.asarray(z) for z in case['series']]
    k=int(np.searchsorted(times,progress*times[-1],side='right')-1)
    k=max(0,min(k,len(times)-1))
    img=Image.new('RGB',(W,H),PAPER);d=ImageDraw.Draw(img)
    put(d,(44,22),'MIT PLANAR PUSHING  /  INDEPENDENT CONFIRMATION',19,'#296657',True)
    caseid=str(row[3]).zfill(4)
    titles={'FP':'The model passed a real failure','FN':'The model rejected a real success',
            'TP':'The model passed a real success','TN':'The model rejected a real failure'}
    put(d,(44,51),titles[case['label']],42,INK,True)
    put(d,(46,110),f'Repeat #{caseid}   ·   Contact s = {row[1]:.1f}   ·   Push angle t = {row[2]:+.1f} rad',23,MUTED)
    put(d,(1240,37),f'Case {total_frames} / 2',18,MUTED,anchor='ra')
    put(d,(46,151),'90 mm square and measured pusher',20,INK,True)
    outline(d,case,series,k)
    limits=bad_gates(row[6:9])+bad_gates(row[9:12])
    vars_to_draw=[1,2] if 0 not in limits else [0,2 if 2 in limits else 1]
    chart(d,486,206,337,189,times,series,vars_to_draw[0],k)
    chart(d,885,206,337,189,times,series,vars_to_draw[1],k)
    xx=489
    for i,tag in enumerate(SOURCE):
        d.line((xx,152,xx+24,152),fill=COLORS[i],width=4);put(d,(xx+31,141),tag,17,COLORS[i],True)
        xx+=[187,189,208][i]
    put(d,(46,444),'Final placement',26,INK,True)
    put(d,(1230,450),f'Experiment time  {times[k]:.2f} / {times[-1]:.2f} s',18,MUTED,anchor='ra')
    top=486
    d.rounded_rectangle((44,top,1230,top+151),5,fill='white',outline=GRID)
    col=[60,468,681,875,1033]
    for x,label in zip(col,['Source','Advance ≥ 6 mm','|Lateral| ≤ 2 mm','|Yaw| ≤ 3°','Decision'],strict=True):
        put(d,(x,top+5),label,18,MUTED,True)
    for i,name in enumerate(SOURCE):
        y=top+35+i*36;vals=row[6+i*3:9+i*3];exceed=bad_gates(vals)
        d.line((54,y-3,1218,y-3),fill=GRID,width=1)
        put(d,(col[0],y),name,21,COLORS[i],True)
        for j,x in enumerate(col[1:4]):put(d,(x,y),f'{vals[j] if j==0 else abs(vals[j]):.2f}',21,'#963d23' if j in exceed else INK,b=j in exceed)
        put(d,(col[4],y),'FAIL' if exceed else 'PASS',21,'#923d25' if exceed else '#1c6254',True)
    put(d,(45,651),'Placement decisions use first / last 10 ms medians. Shading marks final acceptance bands.',18,MUTED)
    put(d,(45,682),'Robot data: MIT MCube  ·  Simulation and evaluation: Shoupeng Wang  ·  MuJoCo 3.3.7',17,'#296657')
    return img


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--explorer',type=Path,default=HERE/'results'/'figures'/'confirmation_explorer.html')
    parser.add_argument('--out',type=Path,default=HERE/'results'/'figures'/'confirmation_replay.mp4')
    args=parser.parse_args()
    html=args.explorer.read_text(encoding='utf-8')
    match=re.search(r'const D=(\{.*?\}), colors=',html,flags=re.S)
    if not match:raise ValueError('Explorer metadata not found.')
    data=json.loads(match[1]);lookup={r[0]:r for r in data['rows']}
    ff=shutil.which('ffmpeg')
    if ff is None:raise RuntimeError('Install FFmpeg with libx264.')
    if len(data['cases'])!=2:raise ValueError('Two confirmation cases expected.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    cmd=[ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),
         '-i','pipe:0','-an','-vcodec','libx264','-threads','2','-pix_fmt','yuv420p','-preset','veryfast',
         '-crf','20','-profile:v','main','-level','3.1','-movflags','+faststart',str(args.out)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i,case in enumerate(data['cases']):
            for f in range(FPS*SECONDS):
                p.stdin.write(frame(case,lookup[case['file']],f,i+1,data).tobytes())
        p.stdin.close()
        if p.wait()!=0:raise RuntimeError('Video encoding failed')
    except BaseException:
        p.kill();p.wait();raise
    print(f'{args.out}: {2*SECONDS}s, {W}×{H}, {FPS}fps')


if __name__=='__main__':main()
