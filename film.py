from base import *
import subprocess,time
from PIL import Image,ImageDraw,ImageFont
from scipy.interpolate import CubicSpline
W,H=1920,1080
FPS=24
# Movie time, camera from/to, depth
starts=[0,9.1,16,22.92,30,37.5,42.5,45.5,50,57.5,62.5,67.5,73,80,87.5,92.5,95,100,105,110,118.92,129,146,154.92,161.75,180]
keys=[round(t*FPS) for t in starts]
srcs='am visitor street market temple soba park shogi return evening'.split()
cams=[
((1.018,380,210.15),(1.127,397,190.15)),
((1.21,430,204),(1.048,374,210)),
((1.117,410,201),(1.249,329,184)),
((1.20,423,244),(1.049,370,209)),
((1.039,376,219),(1.199,421,241)),
((1.24,427,248),(1.113,368,196)),
((1.145,339,208),(1.26,428,201)),
((1.185,389,188),(1.052,376,210)),
((1.166,417,242),(1.02,380,214)),
((1.053,374,224),(1.235,331,251)),
((1.212,387,247),(1.105,406,194)),
((1.088,361,224),(1.247,429,209)),
((1.15,342,237),(1.024,378,211)),
((1.24,312,224),(1.06,396,211)),
((1.085,355,214),(1.207,413,241)),
((1.18,410,210),(1.33,357,265)),
((1.04,389,209),(1.195,349,246)),
((1.189,404,237),(1.039,378,216)),
((1.27,304,247),(1.067,394,214)),
((1.224,328,248),(1.03,380,210)),
((1.49,317,280),(1.019,380,210.3)),
((1.34,469,261),(1.018,380,210.4)),
((1.10,410,229),(1.031,379,211)),
((1.045,368,217),(1.207,357,184)),
((1.075,368,225),(1.009,380,214))]
# Foreground cutouts are placed on separate planes. Camera translation causes differential motion.
layers={
 1:([ (464,428),(458,395),(466,335),(505,292),(566,288),(598,323),(656,313),(691,228),(696,0),(760,0),(760,428)],5,0),
 3:([(438,428),(444,404),(465,393),(477,391),(476,334),(484,327),(492,284),(494,242),(501,217),(492,200),(505,170),(523,155),(542,151),(524,138),(518,113),(526,94),(544,82),(572,81),(590,95),(593,121),(582,145),(585,163),(610,179),(624,223),(615,229),(616,307),(637,427)],-6,1),
 5:([(493,428),(494,351),(511,346),(507,333),(521,336),(537,316),(557,320),(572,307),(599,305),(621,291),(636,297),(660,276),(677,271),(705,258),(720,248),(760,254),(760,427)],8,1),
 6:([(0,0),(57,0),(96,105),(95,160),(135,181),(203,212),(277,216),(236,180),(240,151),(226,138),(197,136),(182,107),(169,102),(171,71),(188,64),(181,35),(204,39),(208,8),(233,6),(240,0),(374,0),(383,26),(394,50),(432,47),(458,61),(441,86),(455,90),(408,279),(393,312),(349,313),(340,332),(307,337),(275,328),(215,321),(181,300),(51,270),(32,427),(0,427)],10,3),
 7:([(0,140),(25,154),(55,153),(101,157),(130,163),(153,157),(158,102),(153,72),(160,43),(188,22),(222,8),(249,13),(270,25),(290,51),(277,95),(268,110),(273,123),(260,140),(258,156),(255,165),(266,195),(292,250),(287,269),(280,282),(278,319),(249,427),(0,427)],2,2),
 8:([(0,0),(495,0),(451,9),(425,32),(387,30),(343,66),(286,44),(262,24),(203,69),(173,82),(87,110),(32,189),(0,219)],9,-5),
 11:([(760,0),(760,428),(453,428),(426,405),(414,361),(431,333),(509,300),(543,258),(553,229),(562,197),(527,218),(505,224),(486,206),(484,191),(465,183),(465,170),(437,161),(440,145),(423,113),(402,91),(376,77),(383,41),(411,11),(426,0)],-3,0),
 12:([(0,0),(418,0),(335,45),(238,77),(178,105),(94,183),(44,238),(13,297),(12,378),(0,382)],9,1),
 13:([(0,428),(0,114),(32,103),(64,93),(65,51),(73,29),(85,17),(119,6),(147,5),(187,15),(209,53),(191,65),(176,107),(159,130),(143,135),(163,135),(188,164),(190,194),(205,230),(188,265),(206,301),(224,368),(244,428)],-5,1),
 14:([(0,64),(79,93),(131,73),(144,42),(177,19),(217,19),(262,39),(281,78),(309,100),(300,114),(268,119),(266,135),(271,148),(259,154),(249,174),(230,184),(194,179),(177,188),(169,239),(151,264),(169,308),(184,324),(195,349),(191,426),(0,428)],-2,-2),
 15:([(341,143),(358,104),(377,64),(402,50),(478,47),(518,34),(557,33),(538,0),(760,0),(760,427),(521,427),(553,245),(571,196),(607,139),(644,115),(595,110),(542,115),(489,158),(447,178),(380,238),(370,283),(324,276),(334,243)],-4,5),
 16:([(0,0),(293,0),(293,73),(240,92),(238,112),(201,117),(213,183),(178,228),(155,255),(170,342),(129,381),(109,427),(0,427)],8,-3),
 18:([(501,88),(512,63),(530,60),(536,0),(560,0),(557,55),(586,64),(602,92),(602,151),(592,180),(577,189),(576,199),(524,196),(520,188),(507,171),(501,133)],7,0),
 19:([(188,427),(190,388),(165,395),(160,375),(165,352),(191,313),(205,301),(205,290),(194,272),(214,231),(227,212),(215,191),(211,201),(196,207),(188,196),(197,181),(209,178),(217,148),(237,138),(261,141),(275,158),(277,180),(319,148),(318,158),(274,193),(268,201),(291,209),(306,229),(300,260),(298,270),(312,295),(338,353),(333,359),(342,384),(331,402),(337,427)],5,-2),
 20:([(0,313),(384,428),(0,428)],-14,0),
 23:([(0,427),(0,322),(32,296),(62,281),(97,270),(115,234),(149,222),(101,215),(81,201),(63,179),(61,148),(82,104),(98,72),(130,37),(167,17),(219,6),(252,9),(286,36),(292,67),(284,99),(281,109),(296,119),(295,127),(292,141),(295,152),(291,159),(293,181),(283,191),(246,193),(226,237),(240,260),(269,275),(288,313),(306,360),(328,389),(337,427)],-6,1)}
def plate(i):
 if i<20:
  a=cv.imread('src/'+srcs[i//2]+'.png')
  a=np.ascontiguousarray(np.split(a,2)[i%2])
  # Keep image edges outside the camera gate.
  return a
 return cv.imread('src/'+['dusk','vista','night','again','night'][i-20]+'.png')
def title():
 # Original title set in Mincho
 im=Image.new('L',(W,H));p=ImageDraw.Draw(im)
 def row(s,fn,size,center,y,tracking):
  font=ImageFont.truetype(fn,size,index=0)
  x=center-(sum(p.textlength(c,font=font) for c in s)+tracking*(len(s)-1))/2
  for c in s:
   p.text((round(x),y),c,font=font,fill=255,anchor='lm')
   x+=p.textlength(c,font=font)+tracking
 row('塔のある町','/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc',95,634,236,17)
 row('Astra6.3','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',33,634,345,9)
 a=np.asarray(im)
 return a,cv.addWeighted(blur(a,4),.65,blur(a,14),1.62,0)
class Shot:
 def __init__(self,i):
  self.i=i;self.a=plate(i)
  h,w=self.a.shape[:2];S=w/760;self.h=h;self.w=w;self.S=S
  if i==0:self.text=title()
  if i in layers:
   ps,dx,dy=layers[i]
   self.dx=dx*S;self.dy=dy*S
   mask=np.zeros((h,w),np.uint8);poly(mask,np.array(ps)*S,255)
   # Extend hidden scenery under edges of foreground plate.
   band=cv.subtract(mask,cv.erode(mask,np.ones((33,33),np.uint8)))
   self.back=cv.inpaint(self.a,band,3,cv.INPAINT_TELEA)
   self.mask=blur(mask,S*(1.5 if i in [1,8,12,16] else .86))
  if i==2:
   mask=np.zeros((h,w),np.uint8)
   poly(mask,np.array([(303,69),(319,56),(465,0),(764,-2),(764,348),(756,368),(744,377),(313,308),(304,296),(300,273)])*S,255)
   self.window=blur(mask,S*1.5)
   b=cv.dilate(mask,np.ones((55,55),np.uint8))
   self.outside=cv.inpaint(self.a,cv.subtract(b,mask),3,cv.INPAINT_TELEA)
  rng=np.random.default_rng(159+i)
  a,b=np.zeros((256,448),'f'),np.zeros((256,448),'f')
  for s,v in [(8,65),(18,47),(42,46),(95,52)]:
   for p in [a,b]:
    p+=cv.resize(rng.normal(0,v,(s,int(s*1.75))).astype('f'),(448,256),interpolation=cv.INTER_CUBIC)
  self.A=a;self.B=b;self.rng=rng
 def frame(self,F):
  i=self.i;T=F/FPS;t=(F-keys[i])/FPS;L=(keys[i+1]-keys[i])/FPS
  u=t/L;v=.62*u+.38*ease(u)
  w,h,S=self.w,self.h,self.S
  raw=self.a;im=raw.copy()
  if i in layers:
   fac=2*v-1
   if i==7:fac=.35*sin(t*5.9)+.37*sin(t*2.9)
   if i==6:fac=1.3*fade(t,.18,1.8)-.73
   if i==11:fac=fade(t,0,4.7)
   if i==15:fac=1.63*fade(t,.22,.82)-.93
   if i==14:fac=sin(t*4.1)*.57
   if i==18:fac=cos(2.8*t+.5)*.39
   dy=self.dy*fac
   if i==19:dy+=1.57*S*sin(t*5.7)
   M=np.float32([[1,0,self.dx*fac],[0,1,dy]])
   im=self.back.copy()
   def warp(a):return cv.warpAffine(a,M,(w,h),borderMode=cv.BORDER_REPLICATE)
   over(im,warp(raw),warp(self.mask))
  amt=[0,.014,0,.135,.134,.137,.12,.123,.094,.095,.068,.044,.17,.157,.13,.146,.105,0,.064,.031,0,0,0,0,0][i]
  tint=0;blue=0;mode=0;opacity=1.
  if i==0:
   opacity=fade(T,0,1.52)
   blue=.27*fade(t,6,0)
   tint=.13*sin(pi*v)
   soft(im,(111+2*t)*S,(213-t)*S,173*S,132*S,27+11*sin(t*.6))
   flock(im,S,t,31,185,71,6,7)
  if i==1:
   flock(im,S,t,709,118,-77,4.4,4)
   furin(im,S,t)
  if i==2:
   mat=np.float32([[1,0,-43*S*v],[0,1,.8*S*sin(t*4)]])
   a=cv.warpAffine(self.outside,mat,(w,h),borderMode=cv.BORDER_REPLICATE)
   over(im,a,self.window)
   train(im,S,t)
   tint=.093+.068*sin(t*2.5)+.078*cos(5.35*t)
  if i==3:leaves(im,S,t,17,11)
  if i==4:cycle(im,S,t)
  if i==8:flock(im,S,t,-64,84,87,5,5,12)
  if i in [9,17]:ripples(im,S,t,i)
  if i in [9,10,16]:water(im,S,t,i)
  if i==11:
   steam(im,S,t,407,301,176,68,27)
   soft(im,225*S,386*S,35*S,41*S,28+16*cos(4.36*t))
  if i==12:
   flock(im,S,t,104,116,81,4,5)
   leaves(im,S,t,38,14)
  if i==13:bubbles(im,S,t)
  if i==14:leaves(im,S,t,64,6)
  if i==18:
   steam(im,S,t,130,352,314,15,45)
   soft(im,551*S,119*S,93*S,119*S,17+5*sin(5*t))
  if i in [5,6,7,8,10,11,13,14,15,16,18,19]:dust(im,S,t,47,17+i)
  if i in [19,20]:stars(im,S,t,820,218)
  if i==20:
   blue=.26*v;mode=1
   soft(im,690*S,199*S,172*S,140*S,36*(1-v))
   flock(im,S,t,834,131,-67,7,10,seed=19)
  if i==21:
   blue=fade(t,.6,16.6)*.94;mode=1
   traffic(im,S,t)
   stars(im,S,t,3450,174)
   soft(im,487*S,20*S,9*S,9*S,100*max(0,sin(t*3.1))**3,(.17,.25,1))
  if i>=22:
   import finale
   if i==23:mode=2;tint=finale.face(T)
   else:
    stars(im,S,t,1580,312)
    nightbirds(im,S,t)
    soft(im,594*S,155*S,10*S,10*S,100*max(0,sin(t*3.1))**3,(.17,.25,1))
    finale.draw(im,S,T)
    if i==24:opacity=fade(T,179.99,177.63)
  if amt>0:
   # Animated shadow from the crowns of the trees.
   a=int(14+12*sin(.55*t));b=int(15+9*cos(.78*t))
   z=cv.addWeighted(self.A[b:b+220,a:a+395],.63,self.B[30-b:250-b,30-a:425-a],.48,126)
   shade=cv.resize(np.uint8(np.clip(z,0,255)),(w,h))
  else:shade=np.full((h,w),126,'uint8')
  fx.lights(ptr(im),w,h,ptr(shade),cf(amt),cf(tint),cf(blue),cf(opacity),mode,cf(t))
  A,B=cams[i];z,x,y=map(float,np.array(A)*(1-v)+np.array(B)*v)
  if i==2:y+=.6*sin(t*6.3)+.4*sin(t*14.3)
  if i==21:y=lerp(261,213.75/z+.6,fade(t,0,11))
  scale=W*z/w
  M=np.array([[scale,0,W*.5-x*S*scale],[0,scale,H*.5-y*S*scale]],'f')
  im=cv.warpAffine(im,M,(W,H),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
  if i==0 and 1.2<t<8.24:
   a,b=self.text;op=fade(t,1.25,2.68)*fade(t,8.18,6.67)
   over(im,np.full_like(im,(48,38,49)),cv.convertScaleAbs(b,alpha=.83*op))
   over(im,np.full_like(im,(225,245,255)),cv.convertScaleAbs(a,alpha=op))
  return im
def produce(a,b,file):
 t0=time.time()
 cmd=['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','-','-filter_threads','1','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-threads','2','-preset','veryfast','-crf','16.5','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',file]
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 first=keys[a];last=keys[b];pr=0
 for i in range(a,b):
  s=Shot(i);print('scene',i,(keys[i]-first),'elapsed',round(time.time()-t0),flush=True)
  for F in range(keys[i],keys[i+1]):
   frame=s.frame(F)
   p.stdin.write(frame.data)
 p.stdin.close();assert p.wait()==0;print('done',round(time.time()-t0))
if __name__=='__main__':
 if sys.argv[1]=='test':
  for j in range(2,len(sys.argv)):
   F=round(float(sys.argv[j])*FPS);i=int(np.searchsorted(keys,F,side='right')-1)
   m=Shot(i).frame(F)
   cv.imwrite('test'+sys.argv[j]+'.jpg',cv.resize(m,(912,513),interpolation=cv.INTER_AREA))
 else:produce(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
