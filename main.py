import json,os
M=lambda x:sorted(x)[len(x)//2]
Q=lambda x:sorted(x)[len(x)//5]
L="no_change step_stable sustained_rise spike_recovery insufficient_data".split()
def A(T,V):
 s=sorted(V);n=len(s);h=.3*s[n//2];bst=None;Z=list(zip(T,V))
 for g in range(n-3):
  if s[g+3]>2.2*s[g]and n-g-3>=5:
   lm=s[g//2];um=s[(g+3+n)//2]
   if um>4*lm:
    lo=[t for t,v in Z if v<=s[g]];hi=[t for t,v in Z if v>=s[g+3]]
    if not(max(lo)<min(hi)and len(lo)>=6 and max(lo)-min(lo)>=10 and um<=6*lm):
     r=s[g+3]/s[g]
     if bst is None or r>bst[0]:bst=(r,g)
 if bst is not None:h=(s[bst[1]]*s[bst[1]+3])**.5
 P=[(t,v)for t,v in Z if v>=h]
 return[t for t,v in P],[v for t,v in P]
def SO(X,Z,n,at,av,k,jw,avs):
 na=len(at);span=at[-1]-at[0];bw=max(1.5,span/120);bk={}
 for i in range(na):bk.setdefault(int((at[i]-at[0])//bw),[]).append(i)
 tb=[];E=[];W=[]
 for key in sorted(bk):
  idx=bk[key];vs=sorted(avs[i]for i in idx);E.append(vs[len(vs)//4]);tb.append(at[idx[len(idx)//2]]);W.append(len(idx))
 nb=len(E)
 if nb<16:return at[k]
 jb=nb-1
 for i in range(nb):
  if tb[i]>=X[jw]:jb=i;break
 bext=M(E[:jb])if jb>=2 else E[0];ez=M(E[-4:]);dz=ez-bext
 if dz<=0:return at[k]
 i10=jb
 for i in range(nb):
  if E[i]>bext+.1*dz:i10=i;break
 def FIT(o,pw):
  bo=M(E[max(0,i10-14):i10])if i10>=2 else E[0]
  pre=[i for i in range(nb)if tb[i]<=o]
  if len(pre)>=4:
   sv=sorted(E[i]for i in pre);bo=sv[len(sv)*2//5]
  post=[i for i in range(nb)if tb[i]>o]
  if len(post)<6:return None
  if pw>9:xk=(pw-20)*(tb[post[-1]]-o);xp=[1.0 if tb[i]-o>xk else 0.0 for i in post]
  else:xp=[(tb[i]-o)**pw for i in post]
  ys=[E[i]-bo for i in post];inv=[1/max(E[i],1e-9)for i in post];inv2=[v*v for v in inv]
  S0=S1=S2=T0=T1=0.0
  for q in range(len(post)):
   w=inv2[q];S0+=w;S1+=w*xp[q];S2+=w*xp[q]*xp[q];T0+=w*ys[q];T1+=w*xp[q]*ys[q]
  cs=[]
  if S2>0 and pw<9:
   sc=T1/S2
   if sc>0:cs.append((0.0,sc))
  det=S0*S2-S1*S1
  if det>1e-12:
   j=(T0*S2-T1*S1)/det;sc=(S0*T1-S1*T0)/det
   if sc>=(.15*bo if pw>9 else 0)and sc>0 and j>=(.25*bo if pw>9 else 0):cs.append((j,sc))
  bst=None
  for j,sc in cs:
   s=sum(W[i]*min(((E[i]-bo)/max(E[i],1e-9))**2,.04)for i in pre)
   for q in range(len(post)):
    r=(j+sc*xp[q]-ys[q])*inv[q];r2=r*r;s+=W[post[q]]*(r2 if r2<.04 else .04)
   s*=1+2.5*j/dz
   if bst is None or s<bst[0]:bst=(s,j,sc,bo)
  return bst
 pk={}
 o=tb[2];omax=tb[nb-6];step=span/55
 while o<=omax:
  for pw in(1.05,1.3,1.65,1.85,2.25,2.65,20.25,20.4,20.55):
   r=FIT(o,pw)
   if r is not None and(pw not in pk or r[0]<pk[pw][0]):pk[pw]=(r[0],o,r)
  o+=step
 if not pk:return at[k]
 def SEL(pk):
  ms=min(v[0]for v in pk.values())
  el=sorted((abs(kk-1.05)if kk<9 else .35,v[0],kk)for kk,v in pk.items()if v[0]<=ms*1.02)
  return pk[el[0][2]]
 o0=SEL(pk)[1];o=o0-step*1.5
 while o<=o0+step*1.5:
  for pw in(.9,1.05,1.4,1.85,2.25,2.65,2.85,20.25,20.4,20.55):
   r=FIT(o,pw)
   if r is not None and(pw not in pk or r[0]<pk[pw][0]):pk[pw]=(r[0],o,r)
  o+=step/4
 sA,oA,rA=SEL(pk);jA=rA[1];boA=rA[3]
 pl=[E[i]for i in range(nb)if oA-2<=tb[i]<=oA+14]
 if len(pl)>=3:
  bo2=M(pl);bq=Q(E[:jb])if jb>=2 else E[0]
  if 1.12*bq<bo2<=1.38*bq and max(pl)-min(pl)<.08*dz:
   pe=None
   for i in range(nb):
    if tb[i]>oA and E[i]>bo2+.02*dz:pe=i;break
   if pe is not None and pe>=1 and tb[pe-1]-oA>=4:oA=tb[pe-1]
 return min(max(oA,at[0]),at[k])
def C(at,av):
 na=len(at);cs=na//40+1
 if cs<3 and na>=18:cs=3
 Y=[M(av[i:i+cs])for i in range(0,na,cs)];X=list(at[::cs]);n=len(Y)
 Z=[min(Y[i],Y[i+1])if i+1<n else Y[i]for i in range(n)]
 def PV(i):return M(Y[i-6:i]or Y[:i])
 j4=max(range(2,n-2),key=lambda i:M(Y[i:i+2])/PV(i));jw=max(range(2,n-2),key=lambda i:min(M(Y[i:i+4]),M(Y[i:]))/PV(i));j1=max(range(2,n-2),key=lambda i:M(Y[i:])/PV(i))
 e=M(Y[-4:]);b4=M(Y[:j4]);pk=max(Y[j4:]);pkmed=sorted(Y[j4:])[-2];bw=X[1]-X[0]if n>1 else 0;te=b4+.5*(pk-b4);pb=j4+Y[j4:].index(pk);l=pb
 while l>j4 and(Y[l-1]>te or(l-2>=j4 and Y[l-2]>te)):l-=1
 r=pb
 while r+1<n and(Y[r+1]>te or(r+2<n and Y[r+2]>te)):r+=1
 espan=X[r]-X[l]+bw
 spike=pk>1.22*b4 and e<b4+.55*(pk-b4)and espan>=3 and(pkmed>1.32*e or espan>=6)and pk>1.03*sorted(Y[:j4])[-2]and sum(1 for i in range(r+2,n)if Y[i]>b4+.65*(pk-b4))<=.25*max(1,n-r-2)
 if not spike and na>=60:
  cs2=max(3,na//120+1);Y2=[M(av[i:i+cs2])for i in range(0,na,cs2)];X2=list(at[::cs2]);n2=len(Y2)
  def PV2(i):return M(Y2[i-6:i]or Y2[:i])
  j4b=max(range(2,n2-2),key=lambda i:M(Y2[i:i+2])/PV2(i));b4b=M(Y2[:j4b]);pkb=max(Y2[j4b:]);pkmedb=sorted(Y2[j4b:])[-2];bw2=X2[1]-X2[0]if n2>1 else 0;te2=b4b+.5*(pkb-b4b);pb2=j4b+Y2[j4b:].index(pkb);l2=pb2;sk=2
  while l2>j4b:
   if Y2[l2-1]>te2:l2-=1
   elif sk and l2-2>=j4b and Y2[l2-2]>te2:l2-=2;sk-=1
   else:break
  r2=pb2;sk=2
  while r2+1<n2:
   if Y2[r2+1]>te2:r2+=1
   elif sk and r2+2<n2 and Y2[r2+2]>te2:r2+=2;sk-=1
   else:break
  espanb=X2[r2]-X2[l2]+bw2;runs2=0;i=j4b
  while i<n2:
   if Y2[i]>te2:runs2+=1;i+=1
   elif i+1<n2 and Y2[i+1]>te2 and runs2:i+=2
   else:i+=1
  if pkb>1.22*b4b and e<b4b+.55*(pkb-b4b)and espanb>=3 and(pkmedb>1.32*e or espanb>=6)and pkb>1.03*sorted(Y2[:j4b])[-2]and sum(1 for i in range(r2+2,n2)if Y2[i]>b4b+.65*(pkb-b4b))<=.25*max(1,n2-r2-2)and runs2<=3:
   spike=True;pk=pkb;b4=b4b;j4=j4b*cs2//cs
 b=M(Y[:jw]);p=M(Y[jw:jw+4]);b0=M(Y[:max(3,n//4)]);mid=M(Y[n//3:2*n//3])
 se=p>1.16*b and M(Y[jw:])>1.12*b and e>1.08*b;ge=e>1.18*b0 and mid>1.04*b0 and e>1.05*mid;gd=Q(Y[jw:])>1.07*Q(Y[:jw])
 if spike:lab=3;pl=pk;j=j4;bb=b4;plz=max(Z[j4:])
 elif(se or ge)and gd:
  ez=M(Z[-4:])
  def FS(jj):
   seg=Z[jj+1:jj+5]
   return len(seg)>=3 and max(seg)-min(seg)<.3*(ez-b)and ez>1.1*M(seg)and Q(seg)>1.15*b and M(seg)<1.5*Q(seg)
  sc=[min(M(Y[i:i+4]),M(Y[i:]))/PV(i)for i in range(2,n-2)];mx=max(sc);jE=2+next(i for i,s in enumerate(sc)if s>=.85*mx)
  sg=Z[jE+2:jE+8]
  if not sg or M(sg)<=1.05*M(Y[:jE]):sg=Z[jw+2:jw+8]or Z[-6:]
  lab=2 if(Q(Z[-6:])>1.12*Q(sg)or FS(jw)or FS(jE))else 1
  if lab==1 and j1<jw and FS(j1)and M(Y[j1:j1+4])>1.10*M(Y[:j1]):lab=2;jw=j1;b=M(Y[:jw]);p=M(Y[jw:jw+4])
  pl=e if lab==2 else p;j=jw;bb=b;plz=M(Z[-4:])if lab==2 else M(Z[jw+2:jw+6]or Z[-4:])
 else:return 0,None
 bz=M(Z[:j]);tz=bz+.35*(plz-bz);jz=j
 for i in range(max(0,j-2),n):
  if Z[i]>tz:jz=i;break
 avs=[M(av[i:i+3])for i in range(na)];ft=X[jz-1]if jz>=1 else at[0];t35=bb+.35*(pl-bb);k=na-1
 for i in range(jz*cs,na):
  if avs[i]>t35:k=i;break
 lo=bb+.3*(pl-bb)
 while k>1 and avs[k-1]>lo and avs[k-2]>lo and at[k-1]>=ft:k-=1
 lt=bb+.15*(pl-bb);li=-1
 for i in range(k-1,-1,-1):
  if at[i]<ft:break
  if avs[i]<=lt:li=i;break
 if li>=0:k=max(k,li+1)
 o=at[k]
 if lab==2:o=SO(X,Z,n,at,av,k,j,avs)
 if lab==3:
  th=bb+.5*(pl-bb);ii=k
  for i in range(k,na):
   if avs[i]>th and at[i]-at[k]<=30:ii=i
  if at[ii]-at[k]+(at[1]-at[0]if na>1 else 0)<2:return 0,None
 if k<6 or at[k]-at[0]<10 or at[-1]-at[k]<14:return 0,None
 t4=bb+.4*(pl-bb);cnt=0
 for i in range(k,na):
  if av[i]>t4:
   lf=av[i-1]if i>0 else t4;rt=av[i+1]if i+1<na else t4
   if lf>t4 or rt>t4:cnt+=1
 if 2<=cnt<=5 and at[-1]-(at[k-1]+at[k])/2<7:return 4,None
 if na-k<7:return 0,None
 return lab,min(max(o,at[0]),at[-1])
def classify(T,V):
 at,av=A(T,V);na=len(at)
 if na<15 or at[-1]-at[0]<14:return L[4],None
 ts=None
 if na>12:
  bC=M(av[:na-8])
  for m in(5,4,3,2):
   if na-m<8:continue
   tail=av[na-m:];q95=sorted(av[:na-m])[(na-m)*19//20]
   if min(tail)>1.22*bC and av[na-m-1]<1.32*bC and M(tail)>1.35*bC and M(tail)>q95 and av[-1]>.82*max(tail)and at[-1]-(at[na-m-1]+at[na-m])/2<7:ts=na-m;break
 if ts is not None:
  l2,o2=C(at[:ts],av[:ts])
  if l2 in(1,2,3)and at[ts-1]-o2>=14 and M(av[max(0,ts-8):ts])>1.15*M(av[:max(3,ts//4)]):return L[l2],o2
  return L[4],None
 l,o=C(at,av);return L[l],o
def main():
 idir=os.environ.get("MAKEFUN_INPUT_DIR","/input");odir=os.environ.get("MAKEFUN_OUTPUT_DIR","/output");os.makedirs(odir,exist_ok=True)
 for f in sorted(os.listdir(idir)):
  if f.endswith(".in"):
   d=json.load(open(os.path.join(idir,f)));lab,o=classify(d["timestamps"],d["values"])
   open(os.path.join(odir,f[:-3]+".out"),"w").write(json.dumps({"label":lab,"onset_time":o})+"\n")
if __name__=="__main__":main()
