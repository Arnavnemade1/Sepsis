import math, random, subprocess, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont
W,H,FPS,DUR=720,1280,30,15.6
random.seed(3)
FONT=lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",s)
beats=[(0,2.0,"In this town, everybody goes out partying except me.","talk"),
(2.3,3.9,"HUSS, HUSS, HUSS, HUSS, HUSS, HUSS!","huss"),
(4.9,6.9,"You see, every single night there's a party somewhere.","talk"),
(7.3,10.5,"Pool parties, pizza parties, even a birthday party for the mayor's goldfish.","count"),
(10.7,14.5,"Nobody here practices anything. Why would they? There's always another party going on.","talk"),
(14.7,15.6,"My best friend Kevin goes to—","cut")]
def cur(t):
    for b in beats:
        if b[0]<=t<=b[1]: return b
def wrap(s,n=22):
    out,l=[],""
    for w in s.split():
        if len(l)+len(w)+1>n: out.append(l);l=w
        else: l=(l+" "+w).strip()
    return out+[l]
def limb(d,p,q,w,c):
    d.line([p,q],fill=c,width=w)
def frame(t):
    im=Image.new("RGB",(W,H),(38,38,48)); d=ImageDraw.Draw(im)
    # gym: floor, mirror wall, rack, windows
    d.rectangle([0,900,W,H],fill=(70,52,40))
    for x in range(0,W,90): d.line([(x,900),(x-40,H)],fill=(55,40,30),width=3)
    d.rectangle([40,120,680,820],fill=(60,75,95))
    for i in range(4): d.line([(40+i*170,120),(120+i*170,820)],fill=(90,105,125),width=4)
    for i in range(5):
        y=860;x=60+i*130;d.rectangle([x,y,x+90,y+14],fill=(30,30,30))
        d.rectangle([x+10,y-30,x+30,y],fill=(200,50,50));d.rectangle([x+60,y-30,x+80,y],fill=(200,50,50))
    b=cur(t); kind=b[3] if b else "talk"
    if kind=="cut":
        im=Image.new("RGB",(W,H),(0,0,0)); d=ImageDraw.Draw(im)
        for i,l in enumerate(wrap(b[2],16)): d.text((W//2,H//2+i*80),l,font=FONT(64),fill="white",anchor="mm")
        return im
    cx=W//2; bob=math.sin(t*14)*8 if kind=="huss" else math.sin(t*2)*3
    top=430+bob
    skin=(245,205,60); shirt=(60,120,230); pants=(40,170,90)
    # legs
    d.rectangle([cx-70,top+330,cx-5,top+620],fill=pants);d.rectangle([cx+5,top+330,cx+70,top+620],fill=pants)
    d.rectangle([cx-85,top+620,cx-5,top+660],fill=(30,30,30));d.rectangle([cx+5,top+620,cx+85,top+660],fill=(30,30,30))
    # torso
    d.rounded_rectangle([cx-110,top,cx+110,top+340],10,fill=shirt)
    # head
    hy=top-190+(5 if kind=="huss" else 0)
    d.rounded_rectangle([cx-95,hy,cx+95,hy+180],18,fill=skin)
    d.rectangle([cx-100,hy-10,cx+100,hy+40],fill=(60,35,20))
    blink=(int(t*3)%11==0)
    for ex in (-45,45):
        if blink: d.line([(cx+ex-14,hy+80),(cx+ex+14,hy+80)],fill="black",width=5)
        else: d.ellipse([cx+ex-14,hy+65,cx+ex+14,hy+95],fill="black")
    # mouth
    talking = b is not None and kind!="cut"
    open_=abs(math.sin(t*22))>0.45 if talking else False
    if kind=="huss": open_=(t*3.75)%1<0.6
    if open_: d.ellipse([cx-28,hy+120,cx+28,hy+165],fill=(120,20,20))
    else: d.line([(cx-25,hy+140),(cx+25,hy+140)],fill="black",width=6)
    # arms: right arm curls dumbbell, left arm gestures
    sh_r=(cx+110,top+30); sh_l=(cx-110,top+30)
    if kind=="huss":
        ph=((t-2.3)*(6/1.6))*math.pi; a=(1-math.cos(ph))/2
    else: a=0.1
    elbow_r=(cx+140,top+190)
    hand_r=(cx+140+ (30*a), top+190-(150*a)-(10*(1-a))+100*(1-a)*0 + 120*(1-a)-120*(1-a)+ (110*(1-a)))
    hand_r=(cx+140+20*a, top+300-230*a)
    limb(d,sh_r,elbow_r,46,skin);limb(d,elbow_r,hand_r,46,skin)
    # dumbbell
    hx,hy2=hand_r; d.rectangle([hx-70,hy2-8,hx+70,hy2+8],fill=(20,20,20))
    for s in (-1,1): d.rectangle([hx+s*70-(18 if s<0 else 0),hy2-40,hx+s*70+(0 if s<0 else 18),hy2+40],fill=(25,25,25))
    if kind=="count":
        n=int(((t-7.3)/3.2)*5)+1; n=min(n,5)
        elbow_l=(cx-190,top+150); hand_l=(cx-170,top-20)
        limb(d,sh_l,elbow_l,46,skin);limb(d,elbow_l,hand_l,46,skin)
        for i in range(n): d.rectangle([hand_l[0]-35+i*16,hand_l[1]-60,hand_l[0]-23+i*16,hand_l[1]],fill=skin)
    else:
        wave_=math.sin(t*5)*30 if kind=="talk" else 0
        elbow_l=(cx-150,top+190); hand_l=(cx-130+wave_,top+330)
        limb(d,sh_l,elbow_l,46,skin);limb(d,elbow_l,hand_l,46,skin)
    # caption
    if b:
        txt=b[2]; col="white"
        if kind=="huss":
            k=min(6,int((t-2.3)/1.6*6)+1); txt=", ".join(["HUSS"]*k)+"!"; col=(255,230,60)
        for i,l in enumerate(wrap(txt)):
            for dx,dy in((-3,0),(3,0),(0,3),(0,-3)): d.text((W//2+dx,60+i*62+dy),l,font=FONT(50),fill="black",anchor="mm")
            d.text((W//2,60+i*62),l,font=FONT(50),fill=col,anchor="mm")
    return im
# audio
sr=44100; n=int(sr*DUR); au=np.zeros(n); tt=np.arange(n)/sr
for s,e,_,k in beats:
    i0,i1=int(s*sr),min(n,int(e*sr)); t=tt[i0:i1]
    if k in("talk","count"):
        env=(np.abs(np.sin(t*2*np.pi*3.7))>0.3)*(0.5+0.5*np.sin(t*2*np.pi*1.3))**0.5
        f0=130+25*np.sin(t*2*np.pi*0.9)
        ph=np.cumsum(2*np.pi*f0/sr); v=sum(np.sin(ph*h)/h for h in range(1,10))
        au[i0:i1]+=0.18*v*env
    elif k=="huss":
        for j in range(6):
            a=int((2.3+j*0.27)*sr); L=int(0.2*sr); seg=np.random.randn(L)*np.hanning(L)
            seg=np.convolve(seg,np.ones(6)/6,'same'); au[a:a+L]+=0.9*seg
    elif k=="cut":
        ph=np.cumsum(2*np.pi*140/sr*np.ones(i1-i0)); au[i0:i1]+=0.15*np.sin(ph)*(t<14.7+0.5)
au=np.clip(au,-1,1)
w=wave.open("a.wav","wb");w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes((au*32000).astype("<i2").tobytes());w.close()
p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-i","a.wav","-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-shortest","huss.mp4"],stdin=subprocess.PIPE)
for f in range(int(DUR*FPS)): p.stdin.write(frame(f/FPS).tobytes())
p.stdin.close();p.wait()
frame(3.2).save("preview.png")
