"""Yatay kapak, yazı solda, kişiler sağda (kalabalık aile sahneleri için; kapak.py yazısı alttaki yüzleri kapatıyorsa).
Kullanım: python3 kapak_yan.py <görsel> <çıktı.jpg> "<satır1>" "<satır2>" "<satır3>" [--merkez 0.49] [--hedef 0.75] [--zoom 1.05] [--ust 0.0]
merkez: kişilerin görseldeki yatay yeri (0-1), hedef: kapakta duracağı yer (0-1). Solda kalan boşluk aynalanıp karartılır.
"""
import argparse, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
W,H=1280,720; FONT="/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf"
p=argparse.ArgumentParser()
for x in ("gorsel","cikti","s1","s2","s3"): p.add_argument(x)
p.add_argument("--merkez",type=float,default=.49); p.add_argument("--hedef",type=float,default=.75)
p.add_argument("--zoom",type=float,default=1.05); p.add_argument("--ust",type=float,default=0.0)
a=p.parse_args()
im=Image.open(a.gorsel).convert("RGB"); s=max(W/im.width,H/im.height)*a.zoom
im=im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS); A=np.asarray(im)
x0=int(im.width*a.merkez-W*a.hedef); y0=int((im.height-H)*a.ust)
ix=np.abs(np.arange(x0,x0+W)); ix=np.where(ix>=im.width,2*im.width-2-ix,ix)
im=Image.fromarray(A[y0:y0+H][:,ix])
im=ImageEnhance.Brightness(ImageEnhance.Contrast(ImageEnhance.Color(im).enhance(1.15)).enhance(1.1)).enhance(.95)
g=np.clip((W*.62-np.arange(W))/(W*.30),0,1)*.80
B=np.asarray(im).astype(float)*(1-g[None,:,None])+np.array([28,6,10])*g[None,:,None]
im=Image.fromarray(B.astype("uint8")); d=ImageDraw.Draw(im)
MW=int(W*.50)
def fit(t,m,b):
    z=b
    while z>40 and d.textlength(t,font=ImageFont.truetype(FONT,z))>m: z-=2
    return ImageFont.truetype(FONT,z)
f=[fit(a.s1,MW,170),fit(a.s2,MW,170),fit(a.s3,MW-50,150)]
bb=[d.textbbox((0,0),t,font=q) for t,q in zip((a.s1,a.s2,a.s3),f)]; h=[b[3]-b[1] for b in bb]
top=(H-(sum(h)+30+44+50))//2; cx=30+MW//2; y=top
def yaz(t,q,b,y,c):
    x=cx-(b[2]-b[0])//2-b[0]
    sh=Image.new("RGBA",(W,H),(0,0,0,0)); ImageDraw.Draw(sh).text((x+5,y-b[1]+6),t,font=q,fill=(0,0,0,230),stroke_width=12,stroke_fill=(0,0,0,230))
    im.paste(Image.new("RGB",(W,H)),(0,0),sh.filter(ImageFilter.GaussianBlur(7)).split()[3])
    ImageDraw.Draw(im).text((x,y-b[1]),t,font=q,fill=c,stroke_width=6,stroke_fill=(30,10,8))
yaz(a.s1,f[0],bb[0],y,(255,205,40)); y+=h[0]+30
yaz(a.s2,f[1],bb[1],y,(255,244,222)); y+=h[1]+44
ImageDraw.Draw(im).rectangle((30,y-10,30+MW,y+h[2]+40),fill=(196,20,28),outline=(255,214,110),width=5)
yaz(a.s3,f[2],bb[2],y+15,(255,255,255))
im.save(a.cikti,quality=93)
